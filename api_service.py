from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import xml.etree.ElementTree as ET
from typing import Any, Optional

import requests

# -----------------------------------------------------------------------------
# 상수 및 카테고리 정의
# -----------------------------------------------------------------------------
KAKAO_ADDRESS_URL = "https://dapi.kakao.com/v2/local/search/address.json"
KAKAO_KEYWORD_URL = "https://dapi.kakao.com/v2/local/search/keyword.json"
KAKAO_CATEGORY_URL = "https://dapi.kakao.com/v2/local/search/category.json"

SDSC_STORE_RADIUS_URL = (
    "https://apis.data.go.kr/B553077/api/open/sdsc2/storeListInRadius"
)
LAND_USE_AR_URL = (
    "https://apis.data.go.kr/1613000/arLandUseInfoService/DTarLandUseInfo"
)
BLD_JIJIGU_URL = (
    "https://apis.data.go.kr/1613000/BldRgstHubService/getBrJijiguInfo"
)
VWORLD_LAND_USE_URL = "https://api.vworld.kr/ned/data/getLandUseAttr"

DEFAULT_TIMEOUT = 10

# 카카오 핵심 집객시설 카테고리
KAKAO_FACILITY_CATEGORIES: list[tuple[str, str]] = [
    ("SW8", "지하철역"),
    ("SC4", "학교"),
    ("AC5", "학원"),
    ("HP8", "병원"),
    ("MT1", "대형마트"),
    ("CS2", "편의점"),
]

# 상권 분석 집계 대상 9대 업종 (표시 순서 고정)
TARGET_STORE_CATEGORIES: list[str] = [
    "한식",
    "주점/호프(생맥주·요리주점)",
    "카페/비알코올음료",
    "분식",
    "치킨",
    "중식/일식",
    "이미용/네일",
    "소매/편의점",
    "학원/교습소",
]


# -----------------------------------------------------------------------------
# 공통 유틸리티
# -----------------------------------------------------------------------------
def decode_data_go_kr_key(api_key: str) -> str:
    """공공데이터포털 인증키 이중 인코딩 오류를 방지하기 위해 unquote 처리합니다."""
    return requests.utils.unquote((api_key or "").strip())


def _clean_address_query(address: str) -> str:
    """주소 검색 성공률을 높이기 위해 괄호, 호수, '외 N필지' 등 부가 표기를 정제합니다."""
    if not address:
        return ""
    cleaned = re.sub(r"\([^)]*\)", " ", address)
    cleaned = re.sub(r"외\s*\d+\s*필지.*", "", cleaned)
    cleaned = re.sub(r"\s+\d+층.*$", "", cleaned)
    cleaned = re.sub(r"\s+지하\s*\d+.*$", "", cleaned)
    cleaned = re.sub(r"\s+[가-힣A-Za-z0-9\-]+호.*$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_land_pnu(raw_pnu: str) -> tuple[str, bool]:
    """19자리 PNU를 정규화하고 집합건축물대장(11번째 자리 '3')인 경우 토지 조회용 '1'로 변환합니다."""
    digits = re.sub(r"\D", "", raw_pnu or "")
    if len(digits) != 19:
        return digits, False

    if digits[10] == "3":
        converted = digits[:10] + "1" + digits[11:]
        return converted, True
    return digits, False


# -----------------------------------------------------------------------------
# 1. 카카오 로컬 API: 주소 → 좌표 변환 & 반경 집객시설 조회
# -----------------------------------------------------------------------------
def geocode_address_kakao(
    kakao_api_key: str,
    jibun_address: str,
    road_address: str = "",
    fallback_address: str = "",
) -> dict[str, Any]:
    """건축물대장 지번 주소(우선)로 카카오 주소 검색 API를 호출해 위도(y)·경도(x) 좌표를 조회합니다."""
    api_key = (kakao_api_key or "").strip()
    if not api_key:
        return {
            "success": False,
            "x": None,
            "y": None,
            "matched_address": "",
            "road_address": "",
            "jibun_address": "",
            "b_code": "",
            "query_used": "",
            "error": "KAKAO_REST_API_KEY가 설정되지 않았습니다.",
        }

    headers = {"Authorization": f"KakaoAK {api_key}"}

    # 우선순위: 지번 주소 원문 → 지번 주소 정제본 → 도로명 주소 → HTML 소재지
    raw_candidates = [
        jibun_address,
        _clean_address_query(jibun_address),
        road_address,
        _clean_address_query(road_address),
        fallback_address,
        _clean_address_query(fallback_address),
    ]
    candidates: list[str] = []
    for cand in raw_candidates:
        c = (cand or "").strip()
        if c and c not in {"미기재", "-"} and c not in candidates:
            candidates.append(c)

    if not candidates:
        return {
            "success": False,
            "x": None,
            "y": None,
            "matched_address": "",
            "road_address": "",
            "jibun_address": "",
            "b_code": "",
            "query_used": "",
            "error": "좌표 변환에 사용할 유효한 주소가 없습니다.",
        }

    last_error = ""
    for query in candidates:
        try:
            resp = requests.get(
                KAKAO_ADDRESS_URL,
                headers=headers,
                params={"query": query, "size": 5},
                timeout=DEFAULT_TIMEOUT,
            )
            if not resp.ok:
                last_error = f"HTTP {resp.status_code}: {resp.text[:150]}"
                continue

            docs = resp.json().get("documents", [])
            if docs:
                doc = docs[0]
                addr_obj = doc.get("address") or {}
                road_obj = doc.get("road_address") or {}
                return {
                    "success": True,
                    "x": float(doc["x"]),
                    "y": float(doc["y"]),
                    "matched_address": doc.get("address_name", query),
                    "road_address": road_obj.get("address_name", ""),
                    "jibun_address": addr_obj.get("address_name", ""),
                    "b_code": addr_obj.get("b_code", ""),
                    "query_used": query,
                    "error": None,
                }
        except Exception as exc:
            last_error = str(exc)

    # 주소 검색 실패 시 키워드 검색으로 보조 시도
    for query in candidates[:2]:
        try:
            resp = requests.get(
                KAKAO_KEYWORD_URL,
                headers=headers,
                params={"query": query, "size": 3},
                timeout=DEFAULT_TIMEOUT,
            )
            if resp.ok:
                docs = resp.json().get("documents", [])
                if docs:
                    doc = docs[0]
                    return {
                        "success": True,
                        "x": float(doc["x"]),
                        "y": float(doc["y"]),
                        "matched_address": doc.get("address_name")
                        or doc.get("place_name")
                        or query,
                        "road_address": doc.get("road_address_name", ""),
                        "jibun_address": doc.get("address_name", ""),
                        "b_code": "",
                        "query_used": f"{query} (키워드 보조)",
                        "error": None,
                    }
        except Exception as exc:
            last_error = str(exc)

    return {
        "success": False,
        "x": None,
        "y": None,
        "matched_address": "",
        "road_address": "",
        "jibun_address": "",
        "b_code": "",
        "query_used": candidates[0],
        "error": last_error or "카카오 주소 검색 결과가 없습니다.",
    }


def _kakao_category_search(
    kakao_api_key: str,
    category_code: str,
    x: float,
    y: float,
    radius: int,
    size: int = 15,
    page: int = 1,
) -> dict[str, Any]:
    """카카오 카테고리 검색 API 단일 호출 헬퍼."""
    resp = requests.get(
        KAKAO_CATEGORY_URL,
        headers={"Authorization": f"KakaoAK {kakao_api_key.strip()}"},
        params={
            "category_group_code": category_code,
            "x": str(x),
            "y": str(y),
            "radius": str(radius),
            "size": str(size),
            "page": str(page),
            "sort": "distance",
        },
        timeout=DEFAULT_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def _kakao_keyword_search_in_radius(
    kakao_api_key: str,
    query: str,
    x: float,
    y: float,
    radius: int,
    category_code: Optional[str] = None,
) -> int:
    """카카오 키워드 검색 API로 특정 반경 내 업종 점포 총 개수(meta.total_count)를 조회합니다."""
    params: dict[str, str] = {
        "query": query,
        "x": str(x),
        "y": str(y),
        "radius": str(radius),
        "size": "1",
        "page": "1",
    }
    if category_code:
        params["category_group_code"] = category_code

    resp = requests.get(
        KAKAO_KEYWORD_URL,
        headers={"Authorization": f"KakaoAK {kakao_api_key.strip()}"},
        params=params,
        timeout=DEFAULT_TIMEOUT,
    )
    resp.raise_for_status()
    meta = resp.json().get("meta", {})
    return int(meta.get("total_count", 0))


def fetch_kakao_key_facilities(
    kakao_api_key: str,
    x: float,
    y: float,
    radii: tuple[int, ...] = (300, 500),
) -> dict[str, Any]:
    """좌표 기준으로 반경 300m·500m 내 핵심 집객시설(SW8, SC4, AC5, HP8, MT1, CS2)을 조회합니다."""
    api_key = (kakao_api_key or "").strip()
    if not api_key:
        return {
            "success": False,
            "rows": [],
            "schools_within_200m": [],
            "error": "KAKAO_REST_API_KEY가 설정되지 않았습니다.",
        }

    results_map: dict[tuple[str, int], dict[str, Any]] = {}
    errors: list[str] = []

    def _task(code: str, radius: int) -> tuple[str, int, dict[str, Any]]:
        data = _kakao_category_search(api_key, code, x, y, radius, size=10, page=1)
        return code, radius, data

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [
            executor.submit(_task, code, radius)
            for code, _ in KAKAO_FACILITY_CATEGORIES
            for radius in radii
        ]
        for fut in as_completed(futures):
            try:
                code, radius, data = fut.result()
                results_map[(code, radius)] = data
            except Exception as exc:
                errors.append(str(exc))

    rows: list[dict[str, Any]] = []
    schools_within_200m: list[str] = []

    for code, label in KAKAO_FACILITY_CATEGORIES:
        d300 = results_map.get((code, 300), {})
        d500 = results_map.get((code, 500), {})

        cnt_300 = int((d300.get("meta") or {}).get("total_count", 0))
        cnt_500 = int((d500.get("meta") or {}).get("total_count", 0))

        # 500m 결과(거리순 정렬)에서 주요 시설명 최대 5개 추출
        docs = d500.get("documents") or d300.get("documents") or []
        names: list[str] = []
        seen_names: set[str] = set()
        for doc in docs:
            place_name = (doc.get("place_name") or "").strip()
            dist_str = (doc.get("distance") or "").strip()
            if code == "SC4" and dist_str.isdigit() and int(dist_str) <= 200 and place_name:
                entry = f"{place_name} ({dist_str}m)"
                if entry not in schools_within_200m:
                    schools_within_200m.append(entry)

            if place_name and place_name not in seen_names:
                seen_names.add(place_name)
                if dist_str:
                    names.append(f"{place_name} ({dist_str}m)")
                else:
                    names.append(place_name)
            if len(names) >= 5:
                break

        rows.append(
            {
                "집객시설": f"{label} ({code})",
                "반경 300m": cnt_300,
                "반경 500m": cnt_500,
                "주요 명칭 (가까운 순)": ", ".join(names) if names else "해당 반경 내 없음",
            }
        )

    return {
        "success": len(rows) > 0 and len(errors) < len(KAKAO_FACILITY_CATEGORIES) * len(radii),
        "rows": rows,
        "schools_within_200m": schools_within_200m,
        "error": "; ".join(errors[:2]) if errors else None,
    }


# -----------------------------------------------------------------------------
# 2. 공공데이터포털 상가(상권)정보 API (storeListInRadius) + 카카오 Fallback
# -----------------------------------------------------------------------------
def classify_sdsc_store(item: dict[str, Any]) -> Optional[str]:
    """소상공인시장진흥공단 상가업소 항목을 9대 핵심 업종 중 하나로 분류합니다."""
    lcls = str(item.get("indsLclsNm") or "")
    mcls = str(item.get("indsMclsNm") or "")
    scls = str(item.get("indsSclsNm") or "")
    ksic = str(item.get("ksicNm") or "")
    combined = f"{lcls} {mcls} {scls} {ksic}"

    # 1) 치킨 (한식/일반음식보다 먼저 판별)
    if "치킨" in combined or "통닭" in combined:
        return "치킨"

    # 2) 주점/호프(생맥주·요리주점)
    if any(
        kw in combined
        for kw in ("주점", "호프", "생맥주", "맥주전문", "유흥", "단란", "이자카야", "포장마차", "와인바", "칵테일")
    ):
        return "주점/호프(생맥주·요리주점)"

    # 3) 카페/비알코올음료
    if any(
        kw in combined
        for kw in ("비알코올", "카페", "커피", "찻집", "다방", "생과일", "주스", "음료점", "티하우스", "디저트")
    ):
        return "카페/비알코올음료"

    # 4) 분식
    if any(kw in combined for kw in ("분식", "김밥", "떡볶이", "간이음식", "라면전문", "만두전문")):
        return "분식"

    # 5) 중식/일식
    if any(
        kw in combined
        for kw in ("중식", "중국", "일식", "일본", "초밥", "스시", "라멘", "돈가스", "돈까스", "우동", "횟집")
    ):
        return "중식/일식"

    # 6) 한식
    if any(
        kw in combined
        for kw in ("한식", "백반", "국밥", "고기", "구이", "찌개", "전골", "해장국", "족발", "보쌈", "냉면", "국수", "칼국수", "삼계탕")
    ):
        return "한식"

    # 7) 이미용/네일
    if any(kw in combined for kw in ("미용", "이용원", "이발", "네일", "피부관리", "헤어", "메이크업", "속눈썹")):
        return "이미용/네일"

    # 8) 학원/교습소
    if "교육" in lcls or any(kw in combined for kw in ("학원", "교습", "어학", "보습", "입시", "태권도", "피아노", "미술교습")):
        return "학원/교습소"

    # 9) 소매/편의점
    if "소매" in lcls or any(kw in combined for kw in ("편의점", "슈퍼마켓", "종합소매", "대형마트", "식료품소매", "잡화")):
        return "소매/편의점"

    return None


def _fetch_sdsc_stores_for_radius(
    decoded_key: str,
    x: float,
    y: float,
    radius: int,
    max_pages: int = 5,
    num_of_rows: int = 1000,
) -> tuple[dict[str, int], int]:
    """공공데이터포털 storeListInRadius API로 단일 반경 내 업종별 점포 수를 집계합니다."""
    counts: dict[str, int] = {cat: 0 for cat in TARGET_STORE_CATEGORIES}
    total_stores = 0

    for page_no in range(1, max_pages + 1):
        resp = requests.get(
            SDSC_STORE_RADIUS_URL,
            params={
                "serviceKey": decoded_key,
                "radius": str(radius),
                "cx": str(x),
                "cy": str(y),
                "numOfRows": str(num_of_rows),
                "pageNo": str(page_no),
                "type": "json",
            },
            timeout=DEFAULT_TIMEOUT,
        )
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}")

        data = resp.json()
        # 공공데이터 게이트웨이 에러 응답 체크
        if "OpenAPI_ServiceResponse" in data:
            hdr = data["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
            msg = hdr.get("returnAuthMsg") or hdr.get("errMsg") or "인증/서비스 오류"
            raise RuntimeError(f"공공데이터 오류({hdr.get('returnReasonCode', '')}): {msg}")

        header = data.get("header") or {}
        result_code = str(header.get("resultCode") or "")
        if result_code == "03":  # NODATA_ERROR -> 0건 정상 처리
            return counts, total_stores
        if result_code and result_code != "00":
            raise RuntimeError(
                f"상권정보 API 오류({result_code}): {header.get('resultMsg', '알 수 없는 오류')}"
            )

        body = data.get("body") or {}
        items = body.get("items") or []
        if isinstance(items, dict):
            items = [items]

        if page_no == 1:
            total_stores = int(body.get("totalCount") or len(items))

        for item in items:
            cat = classify_sdsc_store(item)
            if cat is not None:
                counts[cat] += 1

        if len(items) < num_of_rows or (page_no * num_of_rows) >= total_stores:
            break

    return counts, total_stores


def _fetch_stores_kakao_fallback(
    kakao_api_key: str,
    x: float,
    y: float,
    radii: tuple[int, ...] = (300, 500, 1000),
) -> dict[str, Any]:
    """공공데이터 API 오류/지연 시 카카오 로컬 API(카테고리·키워드)로 반경별 점포 수를 자동 대체 집계합니다."""
    api_key = (kakao_api_key or "").strip()
    if not api_key:
        return {
            "success": False,
            "rows": [],
            "kakao_overview": {},
            "error": "카카오 Fallback 실행을 위한 KAKAO_REST_API_KEY가 없습니다.",
        }

    # 반경별 집계 결과 저장: counts[category][radius]
    counts: dict[str, dict[int, int]] = {
        cat: {r: 0 for r in radii} for cat in TARGET_STORE_CATEGORIES
    }
    kakao_overview: dict[int, dict[str, int]] = {r: {} for r in radii}

    tasks: list[tuple[str, int, Any]] = []

    def _category_count(code: str, r: int) -> int:
        data = _kakao_category_search(api_key, code, x, y, r, size=1, page=1)
        return int((data.get("meta") or {}).get("total_count", 0))

    with ThreadPoolExecutor(max_workers=8) as executor:
        future_map: dict[Any, tuple[str, int]] = {}
        for r in radii:
            # 카테고리 기반 정확 집계
            future_map[executor.submit(_category_count, "FD6", r)] = ("_FD6", r)
            future_map[executor.submit(_category_count, "CE7", r)] = ("카페/비알코올음료", r)
            future_map[executor.submit(_category_count, "CS2", r)] = ("_CS2", r)
            future_map[executor.submit(_category_count, "MT1", r)] = ("_MT1", r)
            future_map[executor.submit(_category_count, "AC5", r)] = ("학원/교습소", r)

            # 음식점·이미용 세부 업종 키워드 반경 집계
            future_map[
                executor.submit(_kakao_keyword_search_in_radius, api_key, "한식", x, y, r, "FD6")
            ] = ("한식", r)
            future_map[
                executor.submit(_kakao_keyword_search_in_radius, api_key, "호프", x, y, r, "FD6")
            ] = ("_호프", r)
            future_map[
                executor.submit(_kakao_keyword_search_in_radius, api_key, "주점", x, y, r, "FD6")
            ] = ("_주점", r)
            future_map[
                executor.submit(_kakao_keyword_search_in_radius, api_key, "분식", x, y, r, "FD6")
            ] = ("분식", r)
            future_map[
                executor.submit(_kakao_keyword_search_in_radius, api_key, "치킨", x, y, r, "FD6")
            ] = ("치킨", r)
            future_map[
                executor.submit(_kakao_keyword_search_in_radius, api_key, "중식", x, y, r, "FD6")
            ] = ("_중식", r)
            future_map[
                executor.submit(_kakao_keyword_search_in_radius, api_key, "일식", x, y, r, "FD6")
            ] = ("_일식", r)
            future_map[
                executor.submit(_kakao_keyword_search_in_radius, api_key, "미용실", x, y, r, None)
            ] = ("_미용실", r)
            future_map[
                executor.submit(_kakao_keyword_search_in_radius, api_key, "네일", x, y, r, None)
            ] = ("_네일", r)

        temp_values: dict[tuple[str, int], int] = {}
        for fut in as_completed(future_map):
            key_name, r = future_map[fut]
            try:
                temp_values[(key_name, r)] = fut.result()
            except Exception:
                temp_values[(key_name, r)] = 0

    for r in radii:
        counts["한식"][r] = temp_values.get(("한식", r), 0)
        counts["주점/호프(생맥주·요리주점)"][r] = max(
            temp_values.get(("_주점", r), 0),
            temp_values.get(("_호프", r), 0),
        )
        counts["카페/비알코올음료"][r] = temp_values.get(("카페/비알코올음료", r), 0)
        counts["분식"][r] = temp_values.get(("분식", r), 0)
        counts["치킨"][r] = temp_values.get(("치킨", r), 0)
        counts["중식/일식"][r] = temp_values.get(("_중식", r), 0) + temp_values.get(("_일식", r), 0)
        counts["이미용/네일"][r] = temp_values.get(("_미용실", r), 0) + temp_values.get(("_네일", r), 0)
        counts["소매/편의점"][r] = temp_values.get(("_CS2", r), 0) + temp_values.get(("_MT1", r), 0)
        counts["학원/교습소"][r] = temp_values.get(("학원/교습소", r), 0)

        kakao_overview[r] = {
            "음식점 전체(FD6)": temp_values.get(("_FD6", r), 0),
            "카페(CE7)": temp_values.get(("카페/비알코올음료", r), 0),
            "편의점(CS2)": temp_values.get(("_CS2", r), 0),
            "학원(AC5)": temp_values.get(("학원/교습소", r), 0),
        }

    rows = [
        {
            "업종": cat,
            "반경 300m": counts[cat].get(300, 0),
            "반경 500m": counts[cat].get(500, 0),
            "반경 1,000m": counts[cat].get(1000, 0),
        }
        for cat in TARGET_STORE_CATEGORIES
    ]

    return {
        "success": True,
        "rows": rows,
        "kakao_overview": kakao_overview,
        "error": None,
    }


def fetch_commercial_stores_by_radius(
    data_go_kr_key: str,
    kakao_api_key: str,
    x: float,
    y: float,
    radii: tuple[int, ...] = (300, 500, 1000),
) -> dict[str, Any]:
    """반경 300m·500m·1,000m 업종별 점포 수를 조회합니다. 공공데이터 API 실패 시 카카오로 자동 대체합니다."""
    decoded_key = decode_data_go_kr_key(data_go_kr_key)
    fallback_reason: Optional[str] = None

    if decoded_key:
        try:
            # 300m를 먼저 호출해 인증키/서비스 정상 여부를 빠르게 확인 (오류 시 즉시 Fallback)
            c300, total_300 = _fetch_sdsc_stores_for_radius(decoded_key, x, y, 300)
            radius_counts: dict[int, dict[str, int]] = {300: c300}
            radius_totals: dict[int, int] = {300: total_300}

            remaining_radii = [r for r in radii if r != 300]
            with ThreadPoolExecutor(max_workers=2) as executor:
                futs = {
                    executor.submit(_fetch_sdsc_stores_for_radius, decoded_key, x, y, r): r
                    for r in remaining_radii
                }
                for fut in as_completed(futs):
                    r = futs[fut]
                    cnts, tot = fut.result()
                    radius_counts[r] = cnts
                    radius_totals[r] = tot

            rows = [
                {
                    "업종": cat,
                    "반경 300m": radius_counts.get(300, {}).get(cat, 0),
                    "반경 500m": radius_counts.get(500, {}).get(cat, 0),
                    "반경 1,000m": radius_counts.get(1000, {}).get(cat, 0),
                }
                for cat in TARGET_STORE_CATEGORIES
            ]
            return {
                "success": True,
                "source": "public_data",
                "source_label": "공공데이터포털 소상공인 상가(상권)정보 API",
                "rows": rows,
                "radius_totals": radius_totals,
                "kakao_overview": {},
                "fallback_reason": None,
            }
        except Exception as exc:
            fallback_reason = str(exc)
    else:
        fallback_reason = "DATA_GO_KR_API_KEY가 설정되지 않았습니다."

    # 자동 Fallback: 카카오 로컬 API 기반 반경 집계
    fb = _fetch_stores_kakao_fallback(kakao_api_key, x, y, radii=radii)
    return {
        "success": fb["success"],
        "source": "kakao_fallback",
        "source_label": "카카오 로컬 API 반경 집계 (자동 대체)",
        "rows": fb["rows"],
        "radius_totals": {},
        "kakao_overview": fb.get("kakao_overview", {}),
        "fallback_reason": fallback_reason,
        "error": fb.get("error"),
    }


# -----------------------------------------------------------------------------
# 3. PNU 기반 토지이용계획 API 자동 조회 (PDF 미첨부 시)
# -----------------------------------------------------------------------------
def _classify_land_use_terms(names: list[str]) -> dict[str, str]:
    """수집된 지역·지구·구역 명칭 목록을 4대 토지이용계획 항목으로 구조화합니다."""
    unique_names: list[str] = []
    for n in names:
        clean = (n or "").strip()
        if clean and clean not in unique_names:
            unique_names.append(clean)

    zoning_regions: list[str] = []
    zoning_districts: list[str] = []
    district_unit_plans: list[str] = []
    restrictions: list[str] = []

    for name in unique_names:
        if any(
            kw in name
            for kw in (
                "상업지역",
                "주거지역",
                "공업지역",
                "녹지지역",
                "관리지역",
                "농림지역",
                "자연환경보전지역",
                "도시지역",
                "준주거",
                "근린상업",
                "일반상업",
                "중심상업",
                "유통상업",
            )
        ):
            zoning_regions.append(name)
        elif "지구단위계획" in name:
            district_unit_plans.append(name)
        elif any(
            kw in name
            for kw in (
                "상대보호구역",
                "절대보호구역",
                "학교환경",
                "학교정화",
                "교육환경",
                "가축사육",
                "과밀억제",
                "대공방어",
                "비행안전",
                "문화재",
                "역사문화",
                "개발제한",
                "정비구역",
                "재정비",
                "보호구역",
            )
        ):
            restrictions.append(name)
        elif "지구" in name:
            zoning_districts.append(name)
        else:
            restrictions.append(name)

    return {
        "용도지역": ", ".join(zoning_regions) if zoning_regions else "확인 필요 (조회 결과 없음)",
        "용도지구": ", ".join(zoning_districts) if zoning_districts else "해당 없음",
        "지구단위계획구역_여부": (
            f"지정 ({', '.join(district_unit_plans)})" if district_unit_plans else "해당 없음"
        ),
        "행위제한_핵심사항": (
            ", ".join(restrictions) if restrictions else "조회된 특이 행위제한 사항 없음"
        ),
    }


def _query_ar_land_use_api(decoded_key: str, pnu: str) -> list[str]:
    """공공데이터포털 토지이용계획정보서비스(arLandUseInfoService) 호출."""
    resp = requests.get(
        LAND_USE_AR_URL,
        params={
            "serviceKey": decoded_key,
            "pnu": pnu,
            "numOfRows": "50",
            "pageNo": "1",
        },
        timeout=DEFAULT_TIMEOUT,
    )
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}")

    text = resp.text.strip()
    names: list[str] = []

    if text.startswith("{"):
        data = resp.json()
        if "OpenAPI_ServiceResponse" in data:
            hdr = data["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
            raise RuntimeError(hdr.get("returnAuthMsg") or hdr.get("errMsg") or "API 오류")
        body = (data.get("response") or {}).get("body") or data.get("body") or {}
        items = (body.get("items") or {}).get("item") if isinstance(body.get("items"), dict) else body.get("items")
        if isinstance(items, dict):
            items = [items]
        for item in items or []:
            for field in ("prposAreaDstrcCodeNm", "uname", "ucodeNm", "jijiguCdNm", "lurisNm"):
                val = (item.get(field) or "").strip()
                if val:
                    names.append(val)
        return names

    # XML 응답 파싱
    root = ET.fromstring(text)
    err_msg = root.findtext(".//returnAuthMsg") or root.findtext(".//errMsg")
    reason_code = root.findtext(".//returnReasonCode")
    if reason_code and reason_code != "00":
        raise RuntimeError(f"오류코드 {reason_code}: {err_msg or '인증/서비스 오류'}")

    for tag in ("prposAreaDstrcCodeNm", "uname", "ucodeNm", "jijiguCdNm", "lurisNm"):
        for elem in root.findall(f".//{tag}"):
            if elem.text and elem.text.strip():
                names.append(elem.text.strip())
    return names


def _query_bld_jijigu_api(decoded_key: str, pnu: str) -> dict[str, Any]:
    """공공데이터포털 건축HUB 지역지구구역정보(getBrJijiguInfo) 보조 조회."""
    sigungu_cd = pnu[:5]
    bjdong_cd = pnu[5:10]
    plat_gb_cd = "0" if pnu[10] == "1" else ("1" if pnu[10] == "2" else "2")
    bun = pnu[11:15]
    ji = pnu[15:19]

    resp = requests.get(
        BLD_JIJIGU_URL,
        params={
            "serviceKey": decoded_key,
            "sigunguCd": sigungu_cd,
            "bjdongCd": bjdong_cd,
            "platGbCd": plat_gb_cd,
            "bun": bun,
            "ji": ji,
            "numOfRows": "50",
            "pageNo": "1",
            "_type": "json",
        },
        timeout=DEFAULT_TIMEOUT,
    )
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}")

    data = resp.json()
    header = (data.get("response") or {}).get("header") or {}
    if header.get("resultCode") not in (None, "00"):
        raise RuntimeError(f"{header.get('resultCode')}: {header.get('resultMsg')}")

    items_wrapper = ((data.get("response") or {}).get("body") or {}).get("items") or {}
    items = items_wrapper.get("item") if isinstance(items_wrapper, dict) else items_wrapper
    if isinstance(items, dict):
        items = [items]

    zoning_regions: list[str] = []
    zoning_districts: list[str] = []
    district_unit_plans: list[str] = []
    restrictions: list[str] = []

    for item in items or []:
        gb_cd = str(item.get("jijiguGbCd") or "").strip()
        gb_nm = str(item.get("jijiguGbCdNm") or "").strip()
        cd_nm = str(item.get("jijiguCdNm") or "").strip()
        etc_nm = str(item.get("etcJijigu") or "").strip()
        label = cd_nm or etc_nm
        if not label:
            continue

        if "지구단위계획" in label or "지구단위계획" in etc_nm:
            if label not in district_unit_plans:
                district_unit_plans.append(label)
        elif gb_cd == "1" or "용도지역" in gb_nm:
            if label not in zoning_regions:
                zoning_regions.append(label)
        elif gb_cd == "2" or "용도지구" in gb_nm:
            if label not in zoning_districts:
                zoning_districts.append(label)
        else:
            if label not in restrictions:
                restrictions.append(label)

    return {
        "item_count": len(items or []),
        "land_use_plan": {
            "용도지역": ", ".join(zoning_regions) if zoning_regions else "미확인 (건축물대장 지역지구 미기재)",
            "용도지구": ", ".join(zoning_districts) if zoning_districts else "해당 없음",
            "지구단위계획구역_여부": (
                f"지정 ({', '.join(district_unit_plans)})" if district_unit_plans else "해당 없음"
            ),
            "행위제한_핵심사항": (
                ", ".join(restrictions) if restrictions else "조회된 기타 구역·제한 없음"
            ),
        },
    }


def _query_vworld_land_use_api(vworld_key: str, pnu: str) -> list[str]:
    """VWorld 국가중점데이터 토지이용계획 속성정보(선택적 보조 조회)."""
    resp = requests.get(
        VWORLD_LAND_USE_URL,
        params={
            "key": vworld_key.strip(),
            "pnu": pnu,
            "format": "json",
            "numOfRows": "50",
            "pageNo": "1",
        },
        timeout=DEFAULT_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    fields = ((data.get("landUses") or {}).get("field")) or []
    if isinstance(fields, dict):
        fields = [fields]
    names: list[str] = []
    for f in fields:
        nm = (f.get("prposAreaDstrcCodeNm") or "").strip()
        if nm:
            names.append(nm)
    return names


def fetch_land_use_by_pnu(
    data_go_kr_key: str,
    raw_pnu: str,
    nearby_schools_200m: Optional[list[str]] = None,
    vworld_api_key: str = "",
) -> dict[str, Any]:
    """토지이용계획확인서 PDF 미첨부 시 19자리 PNU(집합건물 3→1 변환)로 토지이용계획을 자동 조회합니다."""
    query_pnu, was_converted = normalize_land_pnu(raw_pnu)
    if len(query_pnu) != 19:
        return {
            "success": False,
            "source": "invalid_pnu",
            "source_label": "PNU 형식 오류",
            "original_pnu": raw_pnu,
            "query_pnu": query_pnu,
            "pnu_converted_3_to_1": False,
            "land_use_plan": None,
            "notice": f"건축물대장 고유번호(PNU)가 19자리 숫자가 아니어 자동 조회를 건너뛰었습니다. (추출값: {raw_pnu})",
        }

    decoded_key = decode_data_go_kr_key(data_go_kr_key)
    errors: list[str] = []
    land_use_plan: Optional[dict[str, str]] = None
    source = ""
    source_label = ""

    # 1순위: 공공데이터포털 토지이용계획정보서비스 (arLandUseInfoService)
    if decoded_key:
        try:
            ar_names = _query_ar_land_use_api(decoded_key, query_pnu)
            if ar_names:
                land_use_plan = _classify_land_use_terms(ar_names)
                source = "ar_land_use"
                source_label = "공공데이터포털 토지이용계획정보서비스 API"
        except Exception as exc:
            errors.append(f"토지이용계획 API: {exc}")

    # 2순위(선택): VWorld 키가 설정된 경우 getLandUseAttr 조회
    if land_use_plan is None and (vworld_api_key or "").strip():
        try:
            vw_names = _query_vworld_land_use_api(vworld_api_key, query_pnu)
            if vw_names:
                land_use_plan = _classify_land_use_terms(vw_names)
                source = "vworld"
                source_label = "VWorld 토지이용계획 속성정보 API"
        except Exception as exc:
            errors.append(f"VWorld API: {exc}")

    # 3순위: 공공데이터포털 건축HUB 지역지구구역정보 (getBrJijiguInfo — 기존 DATA_GO_KR_API_KEY 즉시 동작)
    if land_use_plan is None and decoded_key:
        try:
            jijigu_res = _query_bld_jijigu_api(decoded_key, query_pnu)
            if jijigu_res["item_count"] > 0:
                land_use_plan = jijigu_res["land_use_plan"]
                source = "bld_jijigu"
                source_label = "공공데이터포털 건축HUB 지역지구구역 API (자동 연동)"
        except Exception as exc:
            errors.append(f"건축HUB 지역지구 API: {exc}")

    # 반경 200m 내 학교 존재 시 상대보호구역(학교환경위생정화구역) 주의 안내 보강
    if land_use_plan is not None and nearby_schools_200m:
        current_restrict = land_use_plan.get("행위제한_핵심사항", "")
        if "보호구역" not in current_restrict and "학교" not in current_restrict:
            school_note = (
                f"⚠️ 반경 200m 내 학교 확인({', '.join(nearby_schools_200m[:3])}) "
                "— 교육환경보호법상 상대보호구역(학교정화구역) 해당 가능성이 높으므로 업종 제한 여부 확인 필요"
            )
            if current_restrict in ("", "조회된 기타 구역·제한 없음", "조회된 특이 행위제한 사항 없음"):
                land_use_plan["행위제한_핵심사항"] = school_note
            else:
                land_use_plan["행위제한_핵심사항"] = f"{current_restrict} / {school_note}"

    if land_use_plan is not None:
        notice_parts: list[str] = []
        if was_converted:
            notice_parts.append(
                f"집합건축물대장 PNU 11번째 자리('3')를 토지 조회용 '1'로 자동 변환하여 조회했습니다 (`{raw_pnu}` → `{query_pnu}`)."
            )
        if source == "bld_jijigu" and errors:
            notice_parts.append(
                "토지이용계획정보서비스 직접 호출이 제한되어 공공데이터 건축HUB 지역지구구역 API로 자동 조회했습니다."
            )
        return {
            "success": True,
            "source": source,
            "source_label": source_label,
            "original_pnu": raw_pnu,
            "query_pnu": query_pnu,
            "pnu_converted_3_to_1": was_converted,
            "land_use_plan": land_use_plan,
            "notice": " ".join(notice_parts),
        }

    return {
        "success": False,
        "source": "failed",
        "source_label": "자동 조회 실패",
        "original_pnu": raw_pnu,
        "query_pnu": query_pnu,
        "pnu_converted_3_to_1": was_converted,
        "land_use_plan": None,
        "notice": "PNU 기반 토지이용계획 API 자동 조회에 실패했습니다. "
        + (" / ".join(errors) if errors else "DATA_GO_KR_API_KEY를 확인해 주세요."),
    }


# -----------------------------------------------------------------------------
# 4. 2단계 전체 파이프라인 통합 오케스트레이터
# -----------------------------------------------------------------------------
def run_stage2_external_analysis(
    kakao_api_key: str,
    data_go_kr_key: str,
    jibun_address: str,
    road_address: str = "",
    html_location: str = "",
    pnu_19: str = "",
    has_land_pdf: bool = False,
    vworld_api_key: str = "",
) -> dict[str, Any]:
    """2단계 외부 API(카카오 좌표/집객시설, 상가업소 반경 집계, PNU 토지이용계획)를 일괄 실행합니다."""
    # 1) 지번 주소 → 위도/경도 좌표 변환
    geocode = geocode_address_kakao(
        kakao_api_key=kakao_api_key,
        jibun_address=jibun_address,
        road_address=road_address,
        fallback_address=html_location,
    )

    facilities: dict[str, Any] = {
        "success": False,
        "rows": [],
        "schools_within_200m": [],
        "error": "좌표 변환 실패로 조회하지 못했습니다.",
    }
    commercial_stores: dict[str, Any] = {
        "success": False,
        "source": "skipped",
        "source_label": "미실행",
        "rows": [],
        "radius_totals": {},
        "kakao_overview": {},
        "fallback_reason": "좌표 변환 실패로 조회하지 못했습니다.",
    }

    # 2) 좌표 확보 시 집객시설(300m/500m) + 업종별 점포 수(300m/500m/1000m) 병렬 실행
    if geocode["success"] and geocode["x"] is not None and geocode["y"] is not None:
        x_val = float(geocode["x"])
        y_val = float(geocode["y"])
        with ThreadPoolExecutor(max_workers=2) as executor:
            fut_fac = executor.submit(
                fetch_kakao_key_facilities, kakao_api_key, x_val, y_val, (300, 500)
            )
            fut_stores = executor.submit(
                fetch_commercial_stores_by_radius,
                data_go_kr_key,
                kakao_api_key,
                x_val,
                y_val,
                (300, 500, 1000),
            )
            facilities = fut_fac.result()
            commercial_stores = fut_stores.result()

    # 3) 토지이용계획확인서 PDF 미첨부 시 PNU 자동 조회
    land_use_auto: Optional[dict[str, Any]] = None
    if not has_land_pdf:
        land_use_auto = fetch_land_use_by_pnu(
            data_go_kr_key=data_go_kr_key,
            raw_pnu=pnu_19,
            nearby_schools_200m=facilities.get("schools_within_200m", []),
            vworld_api_key=vworld_api_key,
        )

    return {
        "geocode": geocode,
        "facilities": facilities,
        "commercial_stores": commercial_stores,
        "land_use_auto": land_use_auto,
    }
