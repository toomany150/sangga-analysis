from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import math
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
KAKAO_COORD2REGION_URL = "https://dapi.kakao.com/v2/local/geo/coord2regioncode.json"

SDSC_STORE_RADIUS_URL = (
    "https://apis.data.go.kr/B553077/api/open/sdsc2/storeListInRadius"
)
LAND_USE_AR_URL = (
    "https://apis.data.go.kr/1613000/arLandUseInfoService/DTarLandUseInfo"
)
BLD_JIJIGU_URL = (
    "https://apis.data.go.kr/1613000/BldRgstHubService/getBrJijiguInfo"
)
BLD_RECAP_TITLE_URL = (
    "https://apis.data.go.kr/1613000/BldRgstHubService/getBrRecapTitleInfo"
)
BLD_TITLE_URL = (
    "https://apis.data.go.kr/1613000/BldRgstHubService/getBrTitleInfo"
)
TAGO_BUS_STOP_URL = (
    "https://apis.data.go.kr/1613000/BusSttnInfoInqireService/getCrdntPrxmtSttnList"
)
MOIS_ADMM_POP_URL = (
    "https://apis.data.go.kr/1741000/admmPpltnHhStus/selectAdmmPpltnHhStus"
)
MOIS_STDG_POP_URL = (
    "https://apis.data.go.kr/1741000/stdgPpltnHhStus/selectStdgPpltnHhStus"
)
MOIS_ADMM_AGE_POP_URL = (
    "https://apis.data.go.kr/1741000/admmSexdAgePpltn/selectAdmmSexdAgePpltn"
)
VWORLD_LAND_USE_URL = "https://api.vworld.kr/ned/data/getLandUseAttr"

# 상권 등급 검증용 핵심 앵커 브랜드 (카카오 키워드 병렬 탐지)
ANCHOR_BRAND_KEYWORDS: list[tuple[str, str, tuple[str, ...]]] = [
    ("스타벅스", "프리미엄 카페", ("스타벅스",)),
    ("올리브영", "H&B 앵커", ("올리브영",)),
    ("다이소", "생활용품 앵커", ("다이소",)),
    ("메가MGC커피", "저가 커피", ("메가MGC커피", "메가커피")),
    ("컴포즈커피", "저가 커피", ("컴포즈커피",)),
    ("이디야커피", "프랜차이즈 카페", ("이디야",)),
    ("맥도날드", "대형 QSR", ("맥도날드",)),
    ("버거킹", "대형 QSR", ("버거킹",)),
    ("파리바게뜨", "베이커리", ("파리바게뜨",)),
    ("배스킨라빈스", "디저트", ("배스킨라빈스",)),
]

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
                b_code = str(addr_obj.get("b_code") or "").strip()
                main_no = re.sub(r"\D", "", str(addr_obj.get("main_address_no") or ""))
                sub_no = re.sub(r"\D", "", str(addr_obj.get("sub_address_no") or ""))
                mtn_flag = "2" if str(addr_obj.get("mountain_yn") or "").upper() == "Y" else "1"
                derived_pnu = (
                    f"{b_code}{mtn_flag}{main_no.zfill(4)}{sub_no.zfill(4)}"
                    if len(b_code) == 10 and main_no
                    else ""
                )
                return {
                    "success": True,
                    "x": float(doc["x"]),
                    "y": float(doc["y"]),
                    "matched_address": doc.get("address_name", query),
                    "road_address": road_obj.get("address_name", ""),
                    "jibun_address": addr_obj.get("address_name", ""),
                    "b_code": b_code,
                    "derived_pnu": derived_pnu,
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


def _fetch_sdsc_page(
    decoded_key: str,
    x: float,
    y: float,
    radius: int,
    page_no: int,
    num_of_rows: int,
) -> dict[str, Any]:
    """공공데이터포털 storeListInRadius 단일 페이지를 조회합니다."""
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
    if "OpenAPI_ServiceResponse" in data:
        hdr = data["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
        msg = hdr.get("returnAuthMsg") or hdr.get("errMsg") or "인증/서비스 오류"
        raise RuntimeError(f"공공데이터 오류({hdr.get('returnReasonCode', '')}): {msg}")

    header = data.get("header") or {}
    result_code = str(header.get("resultCode") or "")
    if result_code == "03":  # NODATA_ERROR -> 0건 정상 처리
        return {"items": [], "totalCount": 0, "nodata": True}
    if result_code and result_code != "00":
        raise RuntimeError(
            f"상권정보 API 오류({result_code}): {header.get('resultMsg', '알 수 없는 오류')}"
        )

    body = data.get("body") or {}
    items = body.get("items") or []
    if isinstance(items, dict):
        items = [items]
    return {
        "items": items,
        "totalCount": int(body.get("totalCount") or len(items)),
        "nodata": False,
    }


def _fetch_sdsc_stores_for_radius(
    decoded_key: str,
    x: float,
    y: float,
    radius: int,
    max_pages: int = 5,
    num_of_rows: int = 1000,
) -> tuple[dict[str, int], int]:
    """공공데이터포털 storeListInRadius API로 단일 반경 내 업종별 점포 수를 병렬 페이징 집계합니다."""
    counts: dict[str, int] = {cat: 0 for cat in TARGET_STORE_CATEGORIES}
    first = _fetch_sdsc_page(decoded_key, x, y, radius, page_no=1, num_of_rows=num_of_rows)
    if first["nodata"]:
        return counts, 0

    total_stores = first["totalCount"]
    all_items = list(first["items"])

    needed_pages = min(max_pages, (total_stores + num_of_rows - 1) // num_of_rows)
    if needed_pages > 1 and len(first["items"]) >= num_of_rows:
        with ThreadPoolExecutor(max_workers=min(4, needed_pages - 1)) as executor:
            futs = [
                executor.submit(_fetch_sdsc_page, decoded_key, x, y, radius, p, num_of_rows)
                for p in range(2, needed_pages + 1)
            ]
            for fut in as_completed(futs):
                page_res = fut.result()
                all_items.extend(page_res["items"])

    for item in all_items:
        cat = classify_sdsc_store(item)
        if cat is not None:
            counts[cat] += 1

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
            # 300m·500m·1,000m 반경을 처음부터 동시에 병렬 호출 (데이터 손실 없이 대기시간 1/3 단축)
            radius_counts: dict[int, dict[str, int]] = {}
            radius_totals: dict[int, int] = {}
            with ThreadPoolExecutor(max_workers=len(radii)) as executor:
                futs = {
                    executor.submit(_fetch_sdsc_stores_for_radius, decoded_key, x, y, r): r
                    for r in radii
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
# 4. 4단계 확장: 정밀 배후·교통·인구 입지 분석
#    (반경 500m 아파트·주거 배후 세대수 / 버스정류장 수 / 행정동 인구통계)
# -----------------------------------------------------------------------------
def _haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> int:
    """두 WGS84 좌표 간 직선 거리를 미터(m) 단위로 계산합니다."""
    r_earth = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = (
        math.sin(dp / 2.0) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    )
    return int(round(2.0 * r_earth * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))))


def fetch_admin_region_kakao(
    kakao_api_key: str,
    x: float,
    y: float,
) -> dict[str, Any]:
    """좌표 기준으로 법정동(B)과 행정동(H) 10자리 코드 및 명칭을 조회합니다."""
    api_key = (kakao_api_key or "").strip()
    if not api_key:
        return {"success": False, "error": "KAKAO_REST_API_KEY가 설정되지 않았습니다."}

    try:
        resp = requests.get(
            KAKAO_COORD2REGION_URL,
            headers={"Authorization": f"KakaoAK {api_key}"},
            params={"x": str(x), "y": str(y)},
            timeout=DEFAULT_TIMEOUT,
        )
        resp.raise_for_status()
        docs = resp.json().get("documents") or []
        b_doc = next((d for d in docs if d.get("region_type") == "B"), {})
        h_doc = next((d for d in docs if d.get("region_type") == "H"), {})
        return {
            "success": bool(b_doc or h_doc),
            "b_code": str(b_doc.get("code") or ""),
            "b_name": str(b_doc.get("address_name") or ""),
            "h_code": str(h_doc.get("code") or ""),
            "h_name": str(h_doc.get("address_name") or ""),
            "sido": str(h_doc.get("region_1depth_name") or b_doc.get("region_1depth_name") or ""),
            "sigungu": str(h_doc.get("region_2depth_name") or b_doc.get("region_2depth_name") or ""),
            "dong": str(h_doc.get("region_3depth_name") or b_doc.get("region_3depth_name") or ""),
            "error": None,
        }
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def _is_valid_residential_doc(doc: dict[str, Any]) -> tuple[bool, str]:
    """카카오 장소 검색 결과가 실제 주거단지(아파트/오피스텔/주상복합 등)인지 필터링합니다."""
    cat = str(doc.get("category_name") or "")
    name = str(doc.get("place_name") or "")
    exclude_keywords = (
        "공인중개사",
        "부동산중개",
        "관리사무소",
        "주차장",
        "상가",
        "놀이터",
        "어린이집",
        "경로당",
        "입구",
        "후문",
        "정문",
        "모델하우스",
        "분양사무실",
    )
    if any(ex in name or ex in cat for ex in exclude_keywords):
        return False, ""

    if "주거시설" in cat or "아파트" in cat or "오피스텔" in cat or "도시형생활주택" in cat:
        if "오피스텔" in cat or "오피스텔" in name:
            return True, "오피스텔"
        if "도시형생활주택" in cat:
            return True, "도시형생활주택"
        if "주상복합" in cat or "주상복합" in name:
            return True, "주상복합"
        return True, "아파트"

    return False, ""


def _lookup_parcel_households(
    kakao_api_key: str,
    decoded_data_key: str,
    jibun_address: str,
    has_officetel: bool,
) -> tuple[int, int, bool]:
    """지번 주소에 대해 건축HUB(총괄표제부→표제부)로 실측 공동주택 세대수(hhldCnt)와 오피스텔 호수(hoCnt)를 조회합니다."""
    if not decoded_data_key or not jibun_address:
        return 0, 0, False

    try:
        r_addr = requests.get(
            KAKAO_ADDRESS_URL,
            headers={"Authorization": f"KakaoAK {kakao_api_key}"},
            params={"query": jibun_address, "size": 1},
            timeout=8,
        )
        if not r_addr.ok:
            return 0, 0, False
        docs = r_addr.json().get("documents") or []
        if not docs:
            return 0, 0, False

        addr_obj = docs[0].get("address") or {}
        b_code = str(addr_obj.get("b_code") or "")
        main_no = str(addr_obj.get("main_address_no") or "").strip()
        sub_no = str(addr_obj.get("sub_address_no") or "").strip()
        if len(b_code) != 10 or not main_no.isdigit():
            return 0, 0, False

        sigungu_cd = b_code[:5]
        bjdong_cd = b_code[5:10]
        plat_gb_cd = "1" if addr_obj.get("mountain_yn") == "Y" else "0"
        bun = main_no.zfill(4)
        ji = sub_no.zfill(4) if sub_no.isdigit() else "0000"

        for endpoint in (BLD_RECAP_TITLE_URL, BLD_TITLE_URL):
            r_bld = requests.get(
                endpoint,
                params={
                    "serviceKey": decoded_data_key,
                    "sigunguCd": sigungu_cd,
                    "bjdongCd": bjdong_cd,
                    "platGbCd": plat_gb_cd,
                    "bun": bun,
                    "ji": ji,
                    "_type": "json",
                    "numOfRows": "30",
                    "pageNo": "1",
                },
                timeout=8,
            )
            if not r_bld.ok:
                continue
            data = r_bld.json()
            items_wrap = ((data.get("response") or {}).get("body") or {}).get("items") or {}
            items = items_wrap.get("item") if isinstance(items_wrap, dict) else items_wrap
            if isinstance(items, dict):
                items = [items]
            if not items:
                continue

            hhld_total = sum(int(item.get("hhldCnt") or 0) for item in items)
            fmly_total = sum(int(item.get("fmlyCnt") or 0) for item in items)
            ho_total = sum(int(item.get("hoCnt") or 0) for item in items)

            households = hhld_total if hhld_total > 0 else fmly_total
            # 상가 호수 혼입 방지를 위해 오피스텔/도시형생활주택 필지일 때만 hoCnt를 오피스텔 호수로 집계
            officetel_units = ho_total if has_officetel else (ho_total if households == 0 else 0)
            if households > 0 or officetel_units > 0:
                return households, officetel_units, True
    except Exception:
        pass

    return 0, 0, False


def fetch_residential_backdrop_500m(
    kakao_api_key: str,
    data_go_kr_key: str,
    x: float,
    y: float,
    radius: int = 500,
    max_lookup_parcels: int = 18,
) -> dict[str, Any]:
    """반경 500m 내 아파트·오피스텔·주거단지를 탐색하고 건축물대장 API로 실측 배후 세대수를 집계합니다."""
    k_key = (kakao_api_key or "").strip()
    if not k_key:
        return {
            "success": False,
            "complex_count": 0,
            "verified_complex_count": 0,
            "total_households": 0,
            "total_officetel_units": 0,
            "total_residential_units": 0,
            "rows": [],
            "source_label": "미실행",
            "error": "KAKAO_REST_API_KEY가 설정되지 않았습니다.",
        }

    headers = {"Authorization": f"KakaoAK {k_key}"}
    # 지번 주소 단위로 중복 합병 (예: 동일 필지 내 아파트+오피스텔 중복 집계 방지)
    parcels: dict[str, dict[str, Any]] = {}

    for query in ("아파트", "오피스텔"):
        for page in (1, 2):
            try:
                resp = requests.get(
                    KAKAO_KEYWORD_URL,
                    headers=headers,
                    params={
                        "query": query,
                        "x": str(x),
                        "y": str(y),
                        "radius": str(radius),
                        "size": "15",
                        "page": str(page),
                        "sort": "distance",
                    },
                    timeout=DEFAULT_TIMEOUT,
                )
                if not resp.ok:
                    break
                payload = resp.json()
                docs = payload.get("documents") or []
                for doc in docs:
                    ok, res_type = _is_valid_residential_doc(doc)
                    if not ok:
                        continue
                    addr = (doc.get("address_name") or "").strip()
                    name = (doc.get("place_name") or "").strip()
                    dist = int(doc["distance"]) if str(doc.get("distance", "")).isdigit() else radius
                    key = addr if addr else name
                    if not key:
                        continue

                    if key not in parcels:
                        parcels[key] = {
                            "names": [name],
                            "types": [res_type],
                            "distance": dist,
                            "address": addr,
                        }
                    else:
                        if name and name not in parcels[key]["names"]:
                            parcels[key]["names"].append(name)
                        if res_type and res_type not in parcels[key]["types"]:
                            parcels[key]["types"].append(res_type)
                        parcels[key]["distance"] = min(parcels[key]["distance"], dist)

                if (payload.get("meta") or {}).get("is_end", True):
                    break
            except Exception:
                break

    sorted_parcels = sorted(parcels.values(), key=lambda p: p["distance"])
    decoded_data_key = decode_data_go_kr_key(data_go_kr_key)

    target_parcels = sorted_parcels[:max_lookup_parcels]
    lookup_results: dict[int, tuple[int, int, bool]] = {}

    if decoded_data_key and target_parcels:
        with ThreadPoolExecutor(max_workers=3) as executor:
            futs = {
                executor.submit(
                    _lookup_parcel_households,
                    k_key,
                    decoded_data_key,
                    p["address"],
                    any(t in ("오피스텔", "도시형생활주택") for t in p["types"]),
                ): idx
                for idx, p in enumerate(target_parcels)
            }
            for fut in as_completed(futs):
                idx = futs[fut]
                try:
                    lookup_results[idx] = fut.result()
                except Exception:
                    lookup_results[idx] = (0, 0, False)

    rows: list[dict[str, Any]] = []
    total_households = 0
    total_officetel_units = 0
    verified_count = 0

    for idx, p in enumerate(target_parcels):
        hhld, off_cnt, verified = lookup_results.get(idx, (0, 0, False))
        if verified:
            verified_count += 1
        total_households += hhld
        total_officetel_units += off_cnt

        display_name = " / ".join(p["names"][:2])
        display_type = "·".join(p["types"])
        rows.append(
            {
                "주거단지명": display_name,
                "유형": display_type,
                "거리(m)": p["distance"],
                "공동주택 세대수": hhld,
                "오피스텔·호수": off_cnt,
                "지번 주소": p["address"] or "-",
            }
        )

    total_units = total_households + total_officetel_units
    return {
        "success": len(sorted_parcels) > 0,
        "complex_count": len(sorted_parcels),
        "analyzed_complex_count": len(target_parcels),
        "verified_complex_count": verified_count,
        "total_households": total_households,
        "total_officetel_units": total_officetel_units,
        "total_residential_units": total_units,
        "rows": rows,
        "source_label": (
            "카카오 반경 500m 주거단지 + 공공데이터 건축HUB(표제부) 실측 세대수"
            if verified_count > 0
            else "카카오 반경 500m 주거단지 탐색"
        ),
        "error": None,
    }


def fetch_bus_stops_nearby(
    data_go_kr_key: str,
    kakao_api_key: str,
    x: float,
    y: float,
) -> dict[str, Any]:
    """반경 300m·500m 내 버스정류장 수와 주요 정류장명을 조회합니다 (국토부 TAGO API 우선)."""
    decoded_key = decode_data_go_kr_key(data_go_kr_key)
    tago_error: Optional[str] = None

    # 1순위: 공공데이터포털 국토교통부 TAGO 좌표기반 근접 버스정류소 조회
    if decoded_key:
        try:
            resp = requests.get(
                TAGO_BUS_STOP_URL,
                params={
                    "serviceKey": decoded_key,
                    "gpsLati": str(y),
                    "gpsLong": str(x),
                    "_type": "json",
                    "numOfRows": "60",
                    "pageNo": "1",
                },
                timeout=DEFAULT_TIMEOUT,
            )
            if not resp.ok:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:150]}")
            data = resp.json()
            if "OpenAPI_ServiceResponse" in data:
                hdr = data["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
                raise RuntimeError(
                    f"코드 {hdr.get('returnReasonCode', '')}: {hdr.get('returnAuthMsg') or hdr.get('errMsg')}"
                )
            header = (data.get("response") or {}).get("header") or {}
            if header.get("resultCode") not in (None, "00"):
                raise RuntimeError(f"{header.get('resultCode')}: {header.get('resultMsg')}")

            items_wrap = ((data.get("response") or {}).get("body") or {}).get("items") or {}
            items = items_wrap.get("item") if isinstance(items_wrap, dict) else items_wrap
            if isinstance(items, dict):
                items = [items]

            stops: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            for item in items or []:
                node_id = str(item.get("nodeid") or "")
                node_nm = str(item.get("nodenm") or "").strip()
                if not node_nm or (node_id and node_id in seen_ids):
                    continue
                if node_id:
                    seen_ids.add(node_id)
                try:
                    lat = float(item["gpslati"])
                    lon = float(item["gpslong"])
                    dist = _haversine_meters(y, x, lat, lon)
                except Exception:
                    dist = 500
                if dist <= 500:
                    stops.append(
                        {
                            "정류장명": node_nm,
                            "정류장번호": str(item.get("nodeno") or "-"),
                            "거리(m)": dist,
                        }
                    )

            stops.sort(key=lambda s: s["거리(m)"])
            cnt_300 = sum(1 for s in stops if s["거리(m)"] <= 300)
            cnt_500 = len(stops)
            top_names: list[str] = []
            seen_names: set[str] = set()
            for s in stops:
                nm = s["정류장명"]
                if nm not in seen_names:
                    seen_names.add(nm)
                    top_names.append(f"{nm} ({s['거리(m)']}m)")
                if len(top_names) >= 6:
                    break

            return {
                "success": True,
                "source": "tago_public_data",
                "source_label": "공공데이터포털 국토교통부(TAGO) 버스정류소정보 API",
                "count_300m": cnt_300,
                "count_500m": cnt_500,
                "major_names": top_names,
                "rows": stops[:15],
                "needs_api_activation": False,
                "notice": "",
            }
        except Exception as exc:
            tago_error = str(exc)
    else:
        tago_error = "DATA_GO_KR_API_KEY가 설정되지 않았습니다."

    # 보조 조회: 카카오 로컬에서 버스터미널/환승센터/심야정류소 확인
    transit_hubs: list[str] = []
    if (kakao_api_key or "").strip():
        headers = {"Authorization": f"KakaoAK {kakao_api_key.strip()}"}
        for q in ("버스정류소", "버스터미널", "환승센터"):
            try:
                r = requests.get(
                    KAKAO_KEYWORD_URL,
                    headers=headers,
                    params={"query": q, "x": str(x), "y": str(y), "radius": "500", "size": "5", "sort": "distance"},
                    timeout=6,
                )
                if r.ok:
                    for doc in r.json().get("documents") or []:
                        nm = (doc.get("place_name") or "").strip()
                        cat = (doc.get("category_name") or "").strip()
                        dist = doc.get("distance") or ""
                        if (
                            nm
                            and ("교통,수송" in cat or "정류" in cat or "터미널" in cat)
                            and ("버스" in nm or "터미널" in nm or "환승" in nm or "정류" in nm)
                        ):
                            label = f"{nm} ({dist}m)" if dist else nm
                            if label not in transit_hubs:
                                transit_hubs.append(label)
            except Exception:
                pass

    return {
        "success": False,
        "source": "tago_pending",
        "source_label": "TAGO 버스정류소 API 활용신청 대기",
        "count_300m": None,
        "count_500m": None,
        "major_names": transit_hubs[:5],
        "rows": [],
        "needs_api_activation": True,
        "notice": (
            "공공데이터포털에서 `국토교통부_(TAGO)_버스정류소정보` 활용신청(무료·자동승인)을 추가하시면 "
            "기존 DATA_GO_KR_API_KEY 그대로 반경 300m·500m 정밀 버스정류장 수가 자동 표시됩니다."
        ),
        "error": tago_error,
    }


def _recent_yyyymm_candidates(months_back: int = 5) -> list[str]:
    """통계 공표 시차를 고려해 최근 N개월의 YYYYMM 목록을 반환합니다."""
    now = datetime.now()
    y, m = now.year, now.month
    result: list[str] = []
    for _ in range(months_back):
        m -= 1
        if m == 0:
            m = 12
            y -= 1
        result.append(f"{y:04d}{m:02d}")
    return result


def _parse_int_safe(val: Any) -> int:
    digits = re.sub(r"[^\d]", "", str(val or ""))
    return int(digits) if digits else 0


def fetch_admin_dong_population(
    data_go_kr_key: str,
    region_info: dict[str, Any],
) -> dict[str, Any]:
    """행정동 코드 기반으로 행정안전부 주민등록 인구 및 세대현황을 조회합니다."""
    h_code = str(region_info.get("h_code") or "")
    b_code = str(region_info.get("b_code") or "")
    h_name = str(region_info.get("h_name") or region_info.get("b_name") or "")

    decoded_key = decode_data_go_kr_key(data_go_kr_key)
    if not decoded_key or (not h_code and not b_code):
        return {
            "success": False,
            "source": "skipped",
            "source_label": "미조회",
            "h_code": h_code,
            "h_name": h_name,
            "stats": None,
            "needs_api_activation": not bool(decoded_key),
            "notice": "행정동 코드 또는 DATA_GO_KR_API_KEY가 없어 행정동 인구통계를 조회하지 못했습니다.",
        }

    ym_list = _recent_yyyymm_candidates(2)
    srch_fr = ym_list[-1]
    srch_to = ym_list[0]
    target_dong_name = str(region_info.get("dong") or "").strip()

    endpoints = []
    if h_code:
        endpoints.append(
            (
                "mois_admm",
                "행정안전부 행정동별 주민등록 인구·세대현황 API",
                MOIS_ADMM_POP_URL,
                {
                    "serviceKey": decoded_key,
                    "admmCd": h_code,
                    "srchFrYm": srch_fr,
                    "srchToYm": srch_to,
                    "lv": "3",
                    "regSeCd": "1",
                    "type": "JSON",
                    "numOfRows": "100",
                    "pageNo": "1",
                },
            )
        )
    if b_code:
        endpoints.append(
            (
                "mois_stdg",
                "행정안전부 법정동별 주민등록 인구·세대현황 API",
                MOIS_STDG_POP_URL,
                {
                    "serviceKey": decoded_key,
                    "stdgCd": b_code,
                    "srchFrYm": srch_fr,
                    "srchToYm": srch_to,
                    "lv": "3",
                    "regSeCd": "1",
                    "type": "JSON",
                    "numOfRows": "100",
                    "pageNo": "1",
                },
            )
        )

    errors: list[str] = []
    for src_key, src_label, url, params in endpoints:
        try:
            resp = requests.get(url, params=params, timeout=20)
            if not resp.ok:
                errors.append(f"HTTP {resp.status_code}: {resp.text[:140]}")
                continue
            data = resp.json()
            if "OpenAPI_ServiceResponse" in data:
                hdr = data["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
                errors.append(hdr.get("returnAuthMsg") or hdr.get("errMsg") or "인증 오류")
                continue

            # 다양한 MOIS 응답 루트 대응 (Response / response)
            root = data.get("Response") or data.get("response") or data
            items_container = root.get("items") or (root.get("body") or {}).get("items") or {}
            items = (
                items_container.get("item")
                if isinstance(items_container, dict)
                else items_container
            )
            if isinstance(items, dict):
                items = [items]
            if not items:
                continue

            # lv=3 응답에 동일 시군구의 모든 행정동이 함께 포함되므로 대상 행정동 코드로 정확히 필터링
            target_code = h_code if src_key == "mois_admm" else b_code
            code_field = "admmCd" if src_key == "mois_admm" else "stdgCd"

            matched = [
                it for it in items if str(it.get(code_field) or "").strip() == target_code
            ]
            if not matched and target_dong_name:
                matched = [
                    it
                    for it in items
                    if str(it.get("dongNm") or it.get("admmNm") or "").strip() == target_dong_name
                ]
            if not matched:
                continue

            # 통/반이 비어 있는 동 합계 행 우선 선택
            dong_totals = [
                it
                for it in matched
                if not str(it.get("tong") or "").strip() and not str(it.get("ban") or "").strip()
            ]
            candidates = dong_totals if dong_totals else matched

            # 가장 최신 통계년월(statsYm) 항목 선택
            candidates_sorted = sorted(
                candidates,
                key=lambda x: str(x.get("statsYm") or x.get("stdrYm") or ""),
                reverse=True,
            )
            latest_ym = str(
                candidates_sorted[0].get("statsYm") or candidates_sorted[0].get("stdrYm") or ""
            )
            latest_rows = [
                it
                for it in candidates_sorted
                if str(it.get("statsYm") or it.get("stdrYm") or "") == latest_ym
            ]

            if len(latest_rows) == 1:
                row = latest_rows[0]
                tot_pop = _parse_int_safe(row.get("totNmprCnt") or row.get("totPpltnCnt"))
                tot_hh = _parse_int_safe(row.get("hhCnt") or row.get("hshldCnt"))
                male_pop = _parse_int_safe(row.get("maleNmprCnt") or row.get("malePpltnCnt"))
                feml_pop = _parse_int_safe(row.get("femlNmprCnt") or row.get("femlPpltnCnt"))
            else:
                tot_pop = sum(_parse_int_safe(r.get("totNmprCnt") or r.get("totPpltnCnt")) for r in latest_rows)
                tot_hh = sum(_parse_int_safe(r.get("hhCnt") or r.get("hshldCnt")) for r in latest_rows)
                male_pop = sum(_parse_int_safe(r.get("maleNmprCnt") or r.get("malePpltnCnt")) for r in latest_rows)
                feml_pop = sum(_parse_int_safe(r.get("femlNmprCnt") or r.get("femlPpltnCnt")) for r in latest_rows)

            if tot_pop > 0 or tot_hh > 0:
                pop_per_hh = round(tot_pop / tot_hh, 2) if tot_hh > 0 else 0.0
                male_ratio = round((male_pop / tot_pop) * 100, 1) if tot_pop > 0 else 0.0
                feml_ratio = round((feml_pop / tot_pop) * 100, 1) if tot_pop > 0 else 0.0
                return {
                    "success": True,
                    "source": src_key,
                    "source_label": src_label,
                    "h_code": h_code,
                    "h_name": h_name,
                    "stats": {
                        "기준년월": latest_ym,
                        "행정동명": h_name,
                        "행정동코드": h_code,
                        "총_인구수": tot_pop,
                        "총_세대수": tot_hh,
                        "세대당_인구": pop_per_hh,
                        "남자_인구수": male_pop,
                        "여자_인구수": feml_pop,
                        "남녀_비율": f"남 {male_ratio}% / 여 {feml_ratio}%",
                    },
                    "needs_api_activation": False,
                    "notice": "",
                }
        except Exception as exc:
            errors.append(str(exc))

    return {
        "success": False,
        "source": "mois_pending",
        "source_label": "행정안전부 인구 API 활용신청 대기",
        "h_code": h_code,
        "h_name": h_name,
        "stats": None,
        "needs_api_activation": True,
        "notice": (
            "공공데이터포털에서 `행정안전부_행정동별(통반단위) 주민등록 인구 및 세대현황` 활용신청(무료·자동승인)을 추가하시면 "
            f"기존 DATA_GO_KR_API_KEY 그대로 `{h_name}` 실측 인구·세대 통계가 자동 연동됩니다."
        ),
        "error": " / ".join(errors[:2]),
    }


def fetch_anchor_brands_nearby(
    kakao_api_key: str,
    x: float,
    y: float,
    radius: int = 500,
) -> dict[str, Any]:
    """반경 300m·500m 내 대기업 검증 핵심 앵커 브랜드(스타벅스·올리브영·다이소 등)를 병렬 탐지합니다."""
    api_key = (kakao_api_key or "").strip()
    if not api_key:
        return {
            "success": False,
            "count_300m": 0,
            "count_500m": 0,
            "brands_300m": [],
            "brands_500m": [],
            "rows": [],
            "summary": "KAKAO_REST_API_KEY 미설정",
        }

    headers = {"Authorization": f"KakaoAK {api_key}"}

    def _probe_brand(
        brand_name: str, role_label: str, match_tokens: tuple[str, ...]
    ) -> Optional[dict[str, Any]]:
        try:
            resp = requests.get(
                KAKAO_KEYWORD_URL,
                headers=headers,
                params={
                    "query": brand_name,
                    "x": str(x),
                    "y": str(y),
                    "radius": str(radius),
                    "size": "5",
                    "sort": "distance",
                },
                timeout=6,
            )
            if not resp.ok:
                return None
            docs = resp.json().get("documents") or []
            matched_docs = []
            for doc in docs:
                pname = (doc.get("place_name") or "").strip()
                if any(tok in pname for tok in match_tokens):
                    dist = int(doc["distance"]) if str(doc.get("distance", "")).isdigit() else radius
                    matched_docs.append((pname, dist))
            if not matched_docs:
                return None
            matched_docs.sort(key=lambda item: item[1])
            nearest_name, nearest_dist = matched_docs[0]
            cnt_300 = sum(1 for _, d in matched_docs if d <= 300)
            return {
                "브랜드": brand_name,
                "구분": role_label,
                "최단거리(m)": nearest_dist,
                "300m 내": cnt_300,
                "500m 내": len(matched_docs),
                "최근접 매장명": nearest_name,
            }
        except Exception:
            return None

    found_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as executor:
        futs = [
            executor.submit(_probe_brand, b_name, role, tokens)
            for b_name, role, tokens in ANCHOR_BRAND_KEYWORDS
        ]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                found_rows.append(res)

    found_rows.sort(key=lambda r: r["최단거리(m)"])
    brands_300 = [f"{r['브랜드']}({r['최단거리(m)']}m)" for r in found_rows if r["최단거리(m)"] <= 300]
    brands_500 = [f"{r['브랜드']}({r['최단거리(m)']}m)" for r in found_rows]

    if brands_300:
        summary = f"반경 300m 내 {len(brands_300)}개 앵커 브랜드({', '.join(brands_300[:5])})"
    elif brands_500:
        summary = f"반경 500m 내 {len(brands_500)}개 앵커 브랜드({', '.join(brands_500[:5])})"
    else:
        summary = "반경 500m 내 주요 앵커 브랜드 미탐지 (생활밀착 근린 상권 성격)"

    return {
        "success": True,
        "count_300m": len(brands_300),
        "count_500m": len(brands_500),
        "brands_300m": brands_300,
        "brands_500m": brands_500,
        "rows": found_rows,
        "summary": summary,
    }


def fetch_admin_dong_age_population(
    data_go_kr_key: str,
    region_info: dict[str, Any],
) -> dict[str, Any]:
    """행정동 코드 기반으로 행정안전부 성·연령별 주민등록 인구 비중(20~30대/40~50대/60대+)을 조회합니다."""
    h_code = str(region_info.get("h_code") or "")
    h_name = str(region_info.get("h_name") or region_info.get("b_name") or "")
    target_dong_name = str(region_info.get("dong") or "").strip()

    decoded_key = decode_data_go_kr_key(data_go_kr_key)
    if not decoded_key or not h_code:
        return {
            "success": False,
            "h_code": h_code,
            "h_name": h_name,
            "stats": None,
            "rows": [],
            "summary": "",
            "notice": "행정동 코드 또는 DATA_GO_KR_API_KEY가 없어 연령별 인구를 조회하지 못했습니다.",
        }

    ym_list = _recent_yyyymm_candidates(2)
    try:
        resp = requests.get(
            MOIS_ADMM_AGE_POP_URL,
            params={
                "serviceKey": decoded_key,
                "admmCd": h_code,
                "srchFrYm": ym_list[-1],
                "srchToYm": ym_list[0],
                "lv": "3",
                "regSeCd": "1",
                "type": "JSON",
                "numOfRows": "100",
                "pageNo": "1",
            },
            timeout=20,
        )
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:140]}")
        data = resp.json()
        if "OpenAPI_ServiceResponse" in data:
            hdr = data["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
            raise RuntimeError(hdr.get("returnAuthMsg") or hdr.get("errMsg") or "인증 오류")

        root = data.get("Response") or data.get("response") or data
        items_container = root.get("items") or (root.get("body") or {}).get("items") or {}
        items = (
            items_container.get("item")
            if isinstance(items_container, dict)
            else items_container
        )
        if isinstance(items, dict):
            items = [items]
        if not items:
            raise RuntimeError("조회된 연령별 인구 데이터가 없습니다.")

        matched = [it for it in items if str(it.get("admmCd") or "").strip() == h_code]
        if not matched and target_dong_name:
            matched = [
                it
                for it in items
                if str(it.get("dongNm") or it.get("admmNm") or "").strip() == target_dong_name
            ]
        if not matched:
            raise RuntimeError("해당 행정동 코드와 일치하는 항목이 없습니다.")

        dong_totals = [
            it
            for it in matched
            if not str(it.get("tong") or "").strip() and not str(it.get("ban") or "").strip()
        ]
        candidates = dong_totals if dong_totals else matched
        candidates.sort(key=lambda x: str(x.get("statsYm") or ""), reverse=True)
        row = candidates[0]

        def _age_sum(decs: tuple[int, ...]) -> int:
            total_v = 0
            for d in decs:
                total_v += _parse_int_safe(row.get(f"male{d}AgeNmprCnt"))
                total_v += _parse_int_safe(row.get(f"feml{d}AgeNmprCnt"))
            return total_v

        age_0_10 = _age_sum((0, 10))
        age_20_30 = _age_sum((20, 30))
        age_40_50 = _age_sum((40, 50))
        age_60_plus = _age_sum((60, 70, 80, 90, 100))
        tot = _parse_int_safe(row.get("totNmprCnt")) or (
            age_0_10 + age_20_30 + age_40_50 + age_60_plus
        )
        if tot <= 0:
            raise RuntimeError("총인구수가 0입니다.")

        groups = [
            ("0~10대 (유소년·청소년)", age_0_10, round(age_0_10 / tot * 100, 1)),
            ("20~30대 (MZ·청년층)", age_20_30, round(age_20_30 / tot * 100, 1)),
            ("40~50대 (핵심 소비층)", age_40_50, round(age_40_50 / tot * 100, 1)),
            ("60대 이상 (시니어층)", age_60_plus, round(age_60_plus / tot * 100, 1)),
        ]
        # 주력 소비 연령층 (20~30대 / 40~50대 / 60대+ 중 최대 비중)
        adult_groups = groups[1:]
        dominant = max(adult_groups, key=lambda g: g[1])
        latest_ym = str(row.get("statsYm") or "")

        summary = (
            f"20~30대 {groups[1][2]}% · 40~50대 {groups[2][2]}% · 60대+ {groups[3][2]}% "
            f"(주력: {dominant[0].split(' ')[0]})"
        )
        table_rows = [
            {"연령대 구분": lbl, "인구수": f"{cnt:,}명", "비중(%)": f"{pct}%"}
            for lbl, cnt, pct in groups
        ]
        return {
            "success": True,
            "source_label": "행정안전부 행정동 성·연령별 주민등록 인구 API",
            "h_code": h_code,
            "h_name": h_name,
            "stats": {
                "기준년월": latest_ym,
                "행정동명": h_name,
                "총_인구수": tot,
                "0_10대_비중": groups[0][2],
                "20_30대_인구": age_20_30,
                "20_30대_비중": groups[1][2],
                "40_50대_인구": age_40_50,
                "40_50대_비중": groups[2][2],
                "60대이상_인구": age_60_plus,
                "60대이상_비중": groups[3][2],
                "주력_연령층": dominant[0],
            },
            "rows": table_rows,
            "summary": summary,
            "notice": "",
        }
    except Exception as exc:
        return {
            "success": False,
            "source_label": "연령별 인구 API 대기/오류",
            "h_code": h_code,
            "h_name": h_name,
            "stats": None,
            "rows": [],
            "summary": "",
            "notice": f"행정동 연령별 인구 조회 실패: {exc}",
        }


def fetch_building_ledger_summary_by_pnu(
    data_go_kr_key: str,
    raw_pnu: str,
) -> dict[str, Any]:
    """건축HUB 표제부 API(getBrTitleInfo)로 지번·도로명주소, 실제 건축물 용도, 사용승인일, 주구조를 보조 조회합니다."""
    decoded_key = decode_data_go_kr_key(data_go_kr_key)
    digits = re.sub(r"\D", "", raw_pnu or "")
    if not decoded_key or len(digits) != 19:
        return {"success": False, "info": None}

    query_pnu = (
        f"{digits[:10]}1{digits[11:]}"
        if digits[10] == "3"
        else digits
    )
    sigungu_cd = query_pnu[:5]
    bjdong_cd = query_pnu[5:10]
    plat_gb_cd = "0" if query_pnu[10] == "1" else ("1" if query_pnu[10] == "2" else "0")
    bun = query_pnu[11:15]
    ji = query_pnu[15:19]

    try:
        resp = requests.get(
            BLD_TITLE_URL,
            params={
                "serviceKey": decoded_key,
                "sigunguCd": sigungu_cd,
                "bjdongCd": bjdong_cd,
                "platGbCd": plat_gb_cd,
                "bun": bun,
                "ji": ji,
                "numOfRows": "10",
                "pageNo": "1",
                "_type": "json",
            },
            timeout=DEFAULT_TIMEOUT,
        )
        if not resp.ok:
            return {"success": False, "info": None}
        data = resp.json()
        items_wrapper = ((data.get("response") or {}).get("body") or {}).get("items") or {}
        items = items_wrapper.get("item") if isinstance(items_wrapper, dict) else items_wrapper
        if isinstance(items, dict):
            items = [items]
        if not items:
            return {"success": False, "info": None}

        # 연면적이 가장 큰 대표 동(주건축물) 우선 선택
        items.sort(key=lambda x: float(x.get("totArea") or 0), reverse=True)
        it = items[0]
        main_purps = str(it.get("mainPurpsCdNm") or "").strip()
        etc_purps = str(it.get("etcPurps") or "").strip()
        if main_purps and etc_purps and etc_purps != main_purps:
            use_str = f"{main_purps} ({etc_purps})"
        else:
            use_str = main_purps or etc_purps

        raw_apr = re.sub(r"\D", "", str(it.get("useAprDay") or ""))
        if len(raw_apr) == 8:
            apr_str = f"{raw_apr[:4]}-{raw_apr[4:6]}-{raw_apr[6:8]}"
        else:
            apr_str = str(it.get("useAprDay") or "").strip()

        return {
            "success": True,
            "info": {
                "지번주소": str(it.get("platPlc") or "").strip(),
                "도로명주소": str(it.get("newPlatPlc") or "").strip(),
                "고유번호_PNU": query_pnu,
                "실제_건축물용도": use_str,
                "사용승인일": apr_str,
                "주구조": str(it.get("strctCdNm") or "").strip(),
            },
        }
    except Exception:
        return {"success": False, "info": None}


# -----------------------------------------------------------------------------
# 5. 2단계 + 4단계 전체 파이프라인 통합 오케스트레이터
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
    """외부 API(카카오 좌표/집객시설/앵커브랜드, 상가업소 반경 집계, PNU 토지이용, 500m 주거세대·버스·행정동/연령별 인구)를 병렬 실행합니다."""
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
    precision_backdrop: dict[str, Any] = {
        "region": {"success": False},
        "residential_500m": {"success": False, "rows": [], "complex_count": 0, "total_residential_units": 0},
        "bus_stops": {"success": False, "count_300m": None, "count_500m": None, "major_names": []},
        "population": {"success": False, "stats": None},
        "age_population": {"success": False, "stats": None, "rows": [], "summary": ""},
        "anchor_brands": {"success": False, "count_300m": 0, "count_500m": 0, "rows": [], "summary": ""},
    }

    # 2) 좌표 확보 시 2·4단계 API + 앵커 브랜드 + 연령별 인구 + PNU 토지이용 + 건축HUB 표제부까지 동시 병렬 실행
    land_use_auto: Optional[dict[str, Any]] = None
    building_info_auto: Optional[dict[str, Any]] = None
    effective_pnu = (
        pnu_19
        if len(re.sub(r"\D", "", pnu_19 or "")) == 19
        else str(geocode.get("derived_pnu") or "")
    )

    if geocode["success"] and geocode["x"] is not None and geocode["y"] is not None:
        x_val = float(geocode["x"])
        y_val = float(geocode["y"])
        with ThreadPoolExecutor(max_workers=9) as executor:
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
            fut_region = executor.submit(
                fetch_admin_region_kakao, kakao_api_key, x_val, y_val
            )
            fut_res = executor.submit(
                fetch_residential_backdrop_500m,
                kakao_api_key,
                data_go_kr_key,
                x_val,
                y_val,
                500,
            )
            fut_bus = executor.submit(
                fetch_bus_stops_nearby,
                data_go_kr_key,
                kakao_api_key,
                x_val,
                y_val,
            )
            fut_anchor = executor.submit(
                fetch_anchor_brands_nearby,
                kakao_api_key,
                x_val,
                y_val,
                500,
            )
            fut_bld_auto = (
                executor.submit(
                    fetch_building_ledger_summary_by_pnu,
                    data_go_kr_key,
                    effective_pnu,
                )
                if effective_pnu
                else None
            )
            fut_land = (
                executor.submit(
                    fetch_land_use_by_pnu,
                    data_go_kr_key,
                    effective_pnu,
                    None,
                    vworld_api_key,
                )
                if not has_land_pdf
                else None
            )

            region_info = fut_region.result()
            fut_pop = executor.submit(
                fetch_admin_dong_population, data_go_kr_key, region_info
            )
            fut_age_pop = executor.submit(
                fetch_admin_dong_age_population, data_go_kr_key, region_info
            )

            facilities = fut_fac.result()
            commercial_stores = fut_stores.result()
            residential_500m = fut_res.result()
            bus_stops = fut_bus.result()
            anchor_brands = fut_anchor.result()
            population = fut_pop.result()
            age_population = fut_age_pop.result()
            if fut_bld_auto is not None:
                building_info_auto = fut_bld_auto.result()
            if fut_land is not None:
                land_use_auto = fut_land.result()

            schools_200 = facilities.get("schools_within_200m") or []
            if land_use_auto and land_use_auto.get("success") and schools_200:
                lup = land_use_auto.get("land_use_plan") or {}
                cur_r = lup.get("행위제한_핵심사항", "")
                if "보호구역" not in cur_r and "학교" not in cur_r:
                    note = (
                        f"⚠️ 반경 200m 내 학교 확인({', '.join(schools_200[:3])}) "
                        "— 교육환경보호법상 상대보호구역(학교정화구역) 해당 가능성 확인 필요"
                    )
                    lup["행위제한_핵심사항"] = (
                        note
                        if cur_r in ("", "조회된 기타 구역·제한 없음", "조회된 특이 행위제한 사항 없음")
                        else f"{cur_r} / {note}"
                    )

            precision_backdrop = {
                "region": region_info,
                "residential_500m": residential_500m,
                "bus_stops": bus_stops,
                "population": population,
                "age_population": age_population,
                "anchor_brands": anchor_brands,
            }
    elif not has_land_pdf:
        land_use_auto = fetch_land_use_by_pnu(
            data_go_kr_key=data_go_kr_key,
            raw_pnu=pnu_19,
            nearby_schools_200m=[],
            vworld_api_key=vworld_api_key,
        )

    return {
        "geocode": geocode,
        "facilities": facilities,
        "commercial_stores": commercial_stores,
        "land_use_auto": land_use_auto,
        "building_info_auto": building_info_auto,
        "precision_backdrop": precision_backdrop,
    }
