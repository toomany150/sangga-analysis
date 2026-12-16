from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Optional

import requests

from api_service import (
    BLD_RECAP_TITLE_URL,
    BLD_TITLE_URL,
    DEFAULT_TIMEOUT,
    KAKAO_CATEGORY_URL,
    KAKAO_KEYWORD_URL,
    decode_data_go_kr_key,
    fetch_admin_dong_age_population,
    fetch_admin_dong_population,
    fetch_admin_region_kakao,
    fetch_building_ledger_summary_by_pnu,
    fetch_bus_stops_nearby,
    fetch_land_use_by_pnu,
    geocode_address_kakao,
)

# -----------------------------------------------------------------------------
# 국토교통부 실거래가 4유형 8종 API 엔드포인트 (기존 DATA_GO_KR_API_KEY 공용)
# -----------------------------------------------------------------------------
RTMS_ENDPOINTS: dict[tuple[str, str], list[str]] = {
    ("아파트", "매매"): [
        "https://apis.data.go.kr/1613000/RTMSDataSvcAptTrade/getRTMSDataSvcAptTrade",
        "https://apis.data.go.kr/1613000/RTMSDataSvcAptTradeDev/getRTMSDataSvcAptTradeDev",
    ],
    ("아파트", "전월세"): [
        "https://apis.data.go.kr/1613000/RTMSDataSvcAptRent/getRTMSDataSvcAptRent",
    ],
    ("오피스텔", "매매"): [
        "https://apis.data.go.kr/1613000/RTMSDataSvcOffiTrade/getRTMSDataSvcOffiTrade",
    ],
    ("오피스텔", "전월세"): [
        "https://apis.data.go.kr/1613000/RTMSDataSvcOffiRent/getRTMSDataSvcOffiRent",
    ],
    ("빌라(연립·다세대)", "매매"): [
        "https://apis.data.go.kr/1613000/RTMSDataSvcRHTrade2/getRTMSDataSvcRHTrade2",
        "https://apis.data.go.kr/1613000/RTMSDataSvcRHTrade/getRTMSDataSvcRHTrade",
    ],
    ("빌라(연립·다세대)", "전월세"): [
        "https://apis.data.go.kr/1613000/RTMSDataSvcRHRent/getRTMSDataSvcRHRent",
    ],
    ("단독·다가구·상가주택", "매매"): [
        "https://apis.data.go.kr/1613000/RTMSDataSvcSHTrade/getRTMSDataSvcSHTrade",
    ],
    ("단독·다가구·상가주택", "전월세"): [
        "https://apis.data.go.kr/1613000/RTMSDataSvcSHRent/getRTMSDataSvcSHRent",
    ],
}


def _recent_deal_ymds(months: int = 6) -> list[str]:
    """최근 N개월 YYYYMM 리스트를 최신순으로 반환합니다."""
    now = datetime.now()
    y, m = now.year, now.month
    out: list[str] = []
    for _ in range(months):
        out.append(f"{y:04d}{m:02d}")
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    return out


def _parse_money_manwon(val: Any) -> int:
    """실거래가 만원 단위 문자열('35,000')을 정수로 변환합니다."""
    digits = re.sub(r"[^\d]", "", str(val or ""))
    return int(digits) if digits else 0


def _parse_float_safe(val: Any) -> float:
    try:
        return float(str(val or "").replace(",", "").strip())
    except Exception:
        return 0.0


def _format_manwon_korean(manwon: int) -> str:
    """만원 단위 숫자를 '3억 5,000만원' 또는 '8,500만원' 형식으로 변환합니다."""
    if manwon <= 0:
        return "0원"
    eok = manwon // 10000
    rem = manwon % 10000
    if eok > 0 and rem > 0:
        return f"{eok:,}억 {rem:,}만원"
    if eok > 0:
        return f"{eok:,}억원"
    return f"{rem:,}만원"


def _xml_text(item: ET.Element, *tags: str) -> str:
    for t in tags:
        v = item.findtext(t)
        if v is not None and v.strip():
            return v.strip()
    return ""


# -----------------------------------------------------------------------------
# 1. 주거 생활 인프라 · 학군(초품아 판정) · 공원 자동 조회 (카카오 로컬)
# -----------------------------------------------------------------------------
def fetch_residential_living_infra(
    kakao_api_key: str,
    x: float,
    y: float,
) -> dict[str, Any]:
    """카카오 로컬 API로 초·중·고 학군(초품아 여부), 학원가, 어린이집, 교통, 마트·병원·약국·은행·공원을 병렬 조회합니다."""
    api_key = (kakao_api_key or "").strip()
    if not api_key:
        return {
            "success": False,
            "schools": {},
            "infra_rows": [],
            "parks": [],
            "chopuma": False,
            "nearest_elem": "",
            "nearest_subway": "",
            "error": "KAKAO_REST_API_KEY 미설정",
        }

    headers = {"Authorization": f"KakaoAK {api_key}"}

    def _cat_query(code: str, radius: int, size: int = 15) -> tuple[int, list[dict[str, Any]]]:
        try:
            resp = requests.get(
                KAKAO_CATEGORY_URL,
                headers=headers,
                params={
                    "category_group_code": code,
                    "x": f"{x:.7f}",
                    "y": f"{y:.7f}",
                    "radius": radius,
                    "sort": "distance",
                    "size": size,
                },
                timeout=DEFAULT_TIMEOUT,
            )
            if not resp.ok:
                return 0, []
            data = resp.json()
            total = int((data.get("meta") or {}).get("total_count", 0))
            return total, data.get("documents") or []
        except Exception:
            return 0, []

    def _park_query(radius: int = 800) -> list[dict[str, Any]]:
        try:
            resp = requests.get(
                KAKAO_KEYWORD_URL,
                headers=headers,
                params={
                    "query": "공원",
                    "x": f"{x:.7f}",
                    "y": f"{y:.7f}",
                    "radius": radius,
                    "sort": "distance",
                    "size": 10,
                },
                timeout=DEFAULT_TIMEOUT,
            )
            if not resp.ok:
                return []
            docs = resp.json().get("documents") or []
            filtered = [
                d
                for d in docs
                if any(
                    kw in str(d.get("category_name") or "")
                    for kw in ("공원", "근린공원", "어린이공원", "생태", "산책", "유원지")
                )
            ]
            return filtered[:5]
        except Exception:
            return []

    queries = [
        ("SC4", 1000, 15),
        ("SW8", 1000, 10),
        ("PS3", 500, 15),
        ("AC5", 500, 15),
        ("AC5", 1000, 15),
        ("MT1", 1000, 10),
        ("CS2", 300, 15),
        ("HP8", 500, 15),
        ("PM9", 500, 15),
        ("BK9", 500, 10),
    ]

    results: dict[tuple[str, int], tuple[int, list[dict[str, Any]]]] = {}
    parks_docs: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_cat_query, c, r, s): (c, r) for c, r, s in queries}
        fut_park = ex.submit(_park_query, 800)
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
        parks_docs = fut_park.result()

    # 초·중·고 학군 분리
    _, sc_docs = results.get(("SC4", 1000), (0, []))
    elem_list: list[str] = []
    mid_list: list[str] = []
    high_list: list[str] = []
    nearest_elem_dist: Optional[int] = None
    nearest_elem_label = ""

    for d in sc_docs:
        nm = str(d.get("place_name") or "").strip()
        cat = str(d.get("category_name") or "")
        dist = int(d.get("distance") or 0)
        if not nm or "병설유치원" in nm or "유치원" in cat:
            continue
        label = f"{nm}({dist}m)"
        if "초등학교" in nm or "초등학교" in cat or nm.endswith("초"):
            elem_list.append(label)
            if nearest_elem_dist is None or dist < nearest_elem_dist:
                nearest_elem_dist = dist
                nearest_elem_label = label
        elif "중학교" in nm or "중학교" in cat:
            mid_list.append(label)
        elif "고등학교" in nm or "고등학교" in cat:
            high_list.append(label)

    chopuma = nearest_elem_dist is not None and nearest_elem_dist <= 350

    # 지하철역
    sw_cnt, sw_docs = results.get(("SW8", 1000), (0, []))
    subway_names = [
        f"{d.get('place_name')}({d.get('distance')}m)" for d in sw_docs[:3] if d.get("place_name")
    ]
    nearest_subway = subway_names[0] if subway_names else ""

    def _top_names(docs: list[dict[str, Any]], limit: int = 3) -> str:
        items = [f"{d.get('place_name')}({d.get('distance')}m)" for d in docs[:limit] if d.get("place_name")]
        return ", ".join(items) if items else "해당 반경 없음"

    park_names = [
        f"{d.get('place_name')}({d.get('distance')}m)" for d in parks_docs[:3] if d.get("place_name")
    ]

    infra_rows = [
        {
            "생활 인프라": "지하철역 (1km)",
            "개수": f"{sw_cnt}개",
            "주요 시설 (가까운 순)": ", ".join(subway_names) if subway_names else "반경 1km 없음",
        },
        {
            "생활 인프라": "초등학교 (1km)",
            "개수": f"{len(elem_list)}개",
            "주요 시설 (가까운 순)": (
                f"{', '.join(elem_list[:3])}" + (" [초품아·도보 5분권]" if chopuma else "")
                if elem_list
                else "반경 1km 없음"
            ),
        },
        {
            "생활 인프라": "중·고등학교 (1km)",
            "개수": f"중 {len(mid_list)} / 고 {len(high_list)}",
            "주요 시설 (가까운 순)": ", ".join((mid_list[:2] + high_list[:2])) or "반경 1km 없음",
        },
        {
            "생활 인프라": "어린이집·유치원 (500m)",
            "개수": f"{results.get(('PS3', 500), (0, []))[0]}개",
            "주요 시설 (가까운 순)": _top_names(results.get(("PS3", 500), (0, []))[1]),
        },
        {
            "생활 인프라": "학원가 (500m / 1km)",
            "개수": f"{results.get(('AC5', 500), (0, []))[0]}개 / {results.get(('AC5', 1000), (0, []))[0]}개",
            "주요 시설 (가까운 순)": _top_names(results.get(("AC5", 500), (0, []))[1]),
        },
        {
            "생활 인프라": "대형마트 (1km)",
            "개수": f"{results.get(('MT1', 1000), (0, []))[0]}개",
            "주요 시설 (가까운 순)": _top_names(results.get(("MT1", 1000), (0, []))[1]),
        },
        {
            "생활 인프라": "병원 / 약국 (500m)",
            "개수": f"병원 {results.get(('HP8', 500), (0, []))[0]} / 약국 {results.get(('PM9', 500), (0, []))[0]}",
            "주요 시설 (가까운 순)": _top_names(results.get(("HP8", 500), (0, []))[1], 2),
        },
        {
            "생활 인프라": "편의점(300m) / 은행(500m)",
            "개수": f"편의점 {results.get(('CS2', 300), (0, []))[0]} / 은행 {results.get(('BK9', 500), (0, []))[0]}",
            "주요 시설 (가까운 순)": _top_names(results.get(("BK9", 500), (0, []))[1], 2),
        },
        {
            "생활 인프라": "공원·녹지 (800m)",
            "개수": f"{len(parks_docs)}개",
            "주요 시설 (가까운 순)": ", ".join(park_names) if park_names else "인근 공원 확인 필요",
        },
    ]

    return {
        "success": True,
        "schools": {
            "elementary": elem_list[:4],
            "middle": mid_list[:4],
            "high": high_list[:4],
            "chopuma": chopuma,
            "nearest_elem": nearest_elem_label,
            "nearest_elem_dist": nearest_elem_dist,
        },
        "chopuma": chopuma,
        "nearest_elem": nearest_elem_label,
        "nearest_subway": nearest_subway,
        "counts": {
            "subway_1km": sw_cnt,
            "daycare_500m": results.get(("PS3", 500), (0, []))[0],
            "academy_500m": results.get(("AC5", 500), (0, []))[0],
            "academy_1km": results.get(("AC5", 1000), (0, []))[0],
            "mart_1km": results.get(("MT1", 1000), (0, []))[0],
            "hospital_500m": results.get(("HP8", 500), (0, []))[0],
            "pharmacy_500m": results.get(("PM9", 500), (0, []))[0],
            "conv_300m": results.get(("CS2", 300), (0, []))[0],
            "bank_500m": results.get(("BK9", 500), (0, []))[0],
            "park_800m": len(parks_docs),
        },
        "parks": park_names,
        "infra_rows": infra_rows,
        "error": None,
    }


# -----------------------------------------------------------------------------
# 2. 건축HUB 표제부/총괄표제부 기반 주거 단지·건물 정밀 스펙 (주차·세대수·승강기)
# -----------------------------------------------------------------------------
def fetch_residential_building_specs(
    data_go_kr_key: str,
    raw_pnu: str,
) -> dict[str, Any]:
    """건축HUB 총괄표제부/표제부로 총 세대수, 총 주차대수(세대당 주차비율), 승강기, 연면적·대지면적을 조회합니다."""
    decoded_key = decode_data_go_kr_key(data_go_kr_key)
    digits = re.sub(r"\D", "", raw_pnu or "")
    if not decoded_key or len(digits) != 19:
        return {"success": False, "specs": None}

    query_pnu = f"{digits[:10]}1{digits[11:]}" if digits[10] == "3" else digits
    params = {
        "serviceKey": decoded_key,
        "sigunguCd": query_pnu[:5],
        "bjdongCd": query_pnu[5:10],
        "platGbCd": "0" if query_pnu[10] == "1" else ("1" if query_pnu[10] == "2" else "0"),
        "bun": query_pnu[11:15],
        "ji": query_pnu[15:19],
        "numOfRows": "30",
        "pageNo": "1",
        "_type": "json",
    }

    def _call(url: str) -> list[dict[str, Any]]:
        try:
            r = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT)
            if not r.ok:
                return []
            body = ((r.json().get("response") or {}).get("body") or {}).get("items") or {}
            items = body.get("item") if isinstance(body, dict) else body
            if isinstance(items, dict):
                return [items]
            return items or []
        except Exception:
            return []

    recap_items = _call(BLD_RECAP_TITLE_URL)
    title_items = _call(BLD_TITLE_URL)
    if not recap_items and not title_items:
        return {"success": False, "specs": None}

    base = recap_items[0] if recap_items else sorted(
        title_items, key=lambda x: float(x.get("totArea") or 0), reverse=True
    )[0]

    hhld = int(_parse_float_safe(base.get("hhldCnt")))
    fmly = int(_parse_float_safe(base.get("fmlyCnt")))
    ho = int(_parse_float_safe(base.get("hoCnt")))
    if hhld == 0 and title_items:
        hhld = sum(int(_parse_float_safe(it.get("hhldCnt"))) for it in title_items)
    if fmly == 0 and title_items:
        fmly = sum(int(_parse_float_safe(it.get("fmlyCnt"))) for it in title_items)
    if ho == 0 and title_items:
        ho = sum(int(_parse_float_safe(it.get("hoCnt"))) for it in title_items)

    total_units = max(hhld, fmly, ho)

    tot_pkng = int(_parse_float_safe(base.get("totPkngCnt")))
    if tot_pkng == 0:
        pk_fields = ("indrMechUtcnt", "oudrMechUtcnt", "indrAutoUtcnt", "oudrAutoUtcnt")
        tot_pkng = sum(int(_parse_float_safe(base.get(f))) for f in pk_fields)
    if tot_pkng == 0 and title_items:
        pk_fields = ("indrMechUtcnt", "oudrMechUtcnt", "indrAutoUtcnt", "oudrAutoUtcnt")
        tot_pkng = sum(
            sum(int(_parse_float_safe(it.get(f))) for f in pk_fields) for it in title_items
        )

    pkng_per_unit = round(tot_pkng / total_units, 2) if (total_units > 0 and tot_pkng > 0) else 0.0

    ride_elv = sum(int(_parse_float_safe(it.get("rideUseElvtCnt"))) for it in (title_items or [base]))
    emgen_elv = sum(int(_parse_float_safe(it.get("emgenUseElvtCnt"))) for it in (title_items or [base]))

    plat_area = round(_parse_float_safe(base.get("platArea")), 2)
    tot_area = round(_parse_float_safe(base.get("totArea")), 2)
    bc_rat = round(_parse_float_safe(base.get("bcRat")), 2)
    vl_rat = round(_parse_float_safe(base.get("vlRat")), 2)

    raw_apr = re.sub(r"\D", "", str(base.get("useAprDay") or ""))
    apr_str = f"{raw_apr[:4]}-{raw_apr[4:6]}-{raw_apr[6:8]}" if len(raw_apr) == 8 else ""
    bld_age_years = (datetime.now().year - int(raw_apr[:4])) if len(raw_apr) >= 4 else None

    return {
        "success": True,
        "specs": {
            "건물명": str(base.get("bldNm") or "").strip(),
            "도로명주소": str(base.get("newPlatPlc") or "").strip(),
            "지번주소": str(base.get("platPlc") or "").strip(),
            "주용도": str(base.get("mainPurpsCdNm") or "").strip(),
            "주구조": str(base.get("strctCdNm") or "").strip(),
            "사용승인일": apr_str,
            "연식_년차": bld_age_years,
            "총_세대_호수": total_units,
            "세대수": hhld,
            "가구수": fmly,
            "호수": ho,
            "총_주차대수": tot_pkng,
            "세대당_주차대수": pkng_per_unit,
            "승강기_총수": ride_elv + emgen_elv,
            "대지면적_㎡": plat_area,
            "연면적_㎡": tot_area,
            "건폐율": bc_rat,
            "용적률": vl_rat,
        },
    }


# -----------------------------------------------------------------------------
# 3. 국토교통부 실거래가 4유형 8종 API 자동 조회 (최근 6개월 병렬 수집)
# -----------------------------------------------------------------------------
def fetch_real_transactions(
    data_go_kr_key: str,
    property_type: str,
    deal_type: str,
    lawd_cd: str,
    target_dong: str = "",
    target_complex: str = "",
    target_area_sqm: float = 0.0,
    months: int = 6,
) -> dict[str, Any]:
    """주거 유형(아파트/오피스텔/빌라/단독·다가구)과 거래 유형(매매/전월세)에 맞는 국토부 실거래가 API를 조회합니다."""
    decoded_key = decode_data_go_kr_key(data_go_kr_key)
    rtms_deal = "매매" if deal_type == "매매" else "전월세"
    urls = RTMS_ENDPOINTS.get((property_type, rtms_deal)) or RTMS_ENDPOINTS[("아파트", "매매")]

    if not decoded_key or len(lawd_cd) != 5:
        return {
            "success": False,
            "property_type": property_type,
            "deal_type": rtms_deal,
            "count": 0,
            "rows": [],
            "summary": "",
            "avg_price_text": "",
            "avg_per_sqm_text": "",
            "notice": "법정동 코드(5자리) 또는 DATA_GO_KR_API_KEY가 없어 실거래가를 조회하지 못했습니다.",
        }

    ymds = _recent_deal_ymds(months)
    dong_clean = re.sub(r"\s+", "", (target_dong or "").strip())
    complex_clean = re.sub(r"\s+", "", (target_complex or "").strip())

    def _fetch_month(url: str, ymd: str) -> tuple[str, list[dict[str, Any]], str]:
        try:
            resp = requests.get(
                url,
                params={
                    "serviceKey": decoded_key,
                    "LAWD_CD": lawd_cd,
                    "DEAL_YMD": ymd,
                    "pageNo": "1",
                    "numOfRows": "300",
                },
                timeout=DEFAULT_TIMEOUT,
            )
            if resp.status_code == 403:
                return "403", [], "해당 실거래가 API 미신청 또는 활성화 대기 중 (data.go.kr)"
            if not resp.ok:
                return f"HTTP_{resp.status_code}", [], f"HTTP {resp.status_code}"

            root = ET.fromstring(resp.text)
            reason_code = root.findtext(".//returnReasonCode")
            if reason_code and reason_code != "00":
                msg = root.findtext(".//returnAuthMsg") or root.findtext(".//errMsg") or "인증 오류"
                return reason_code, [], msg

            res_code = root.findtext(".//resultCode") or "00"
            if res_code not in ("00", "000", ""):
                return res_code, [], root.findtext(".//resultMsg") or "API 오류"

            parsed_items: list[dict[str, Any]] = []
            for it in root.findall(".//item"):
                umd = _xml_text(it, "umdNm", "법정동")
                if dong_clean and dong_clean not in re.sub(r"\s+", "", umd):
                    continue

                name = _xml_text(
                    it, "aptNm", "offiNm", "mhouseNm", "houseType", "아파트", "단지", "연립다세대", "주택유형"
                ) or property_type
                dy = _xml_text(it, "dealYear", "년")
                dm = _xml_text(it, "dealMonth", "월").zfill(2)
                dd = _xml_text(it, "dealDay", "일").zfill(2)
                deal_date = f"{dy}-{dm}-{dd}" if dy else ymd

                area_ex = _parse_float_safe(_xml_text(it, "excluUseAr", "전용면적"))
                area_tot = _parse_float_safe(_xml_text(it, "totalFloorAr", "연면적"))
                area_land = _parse_float_safe(_xml_text(it, "plottageAr", "대지면적"))
                area_ref = area_ex or area_tot or area_land
                floor_v = _xml_text(it, "floor", "층") or "-"
                build_yr = _xml_text(it, "buildYear", "건축년도")

                if rtms_deal == "매매":
                    amt = _parse_money_manwon(_xml_text(it, "dealAmount", "거래금액"))
                    if amt <= 0:
                        continue
                    price_disp = _format_manwon_korean(amt)
                    per_sqm = int(round(amt / area_ref)) if area_ref > 0 else 0
                    parsed_items.append(
                        {
                            "계약일": deal_date,
                            "단지/유형": name,
                            "법정동": umd,
                            "면적(㎡)": f"{area_ref:.2f}㎡" if area_ref > 0 else "-",
                            "층": f"{floor_v}층" if floor_v not in ("-", "") else "-",
                            "실거래가": price_disp,
                            "㎡당 단가": f"{per_sqm:,}만원/㎡" if per_sqm > 0 else "-",
                            "_amt": amt,
                            "_rent": 0,
                            "_area": area_ref,
                            "_per_sqm": per_sqm,
                            "_build_yr": build_yr,
                        }
                    )
                else:
                    dep = _parse_money_manwon(_xml_text(it, "deposit", "보증금액", "보증금"))
                    mrent = _parse_money_manwon(_xml_text(it, "monthlyRent", "월세금액", "월세"))
                    if dep <= 0 and mrent <= 0:
                        continue
                    if deal_type == "전세" and mrent > 0:
                        continue
                    if deal_type == "월세" and mrent == 0:
                        continue
                    price_disp = (
                        f"전세 {_format_manwon_korean(dep)}"
                        if mrent == 0
                        else f"{_format_manwon_korean(dep)} / 월 {mrent:,}만원"
                    )
                    parsed_items.append(
                        {
                            "계약일": deal_date,
                            "단지/유형": name,
                            "법정동": umd,
                            "면적(㎡)": f"{area_ref:.2f}㎡" if area_ref > 0 else "-",
                            "층": f"{floor_v}층" if floor_v not in ("-", "") else "-",
                            "실거래가": price_disp,
                            "㎡당 단가": "-",
                            "_amt": dep,
                            "_rent": mrent,
                            "_area": area_ref,
                            "_per_sqm": 0,
                            "_build_yr": build_yr,
                        }
                    )
            return "00", parsed_items, ""
        except Exception as exc:
            return "ERR", [], str(exc)[:120]

    all_items: list[dict[str, Any]] = []
    last_notice = ""
    active_url = urls[0]

    # 첫 달로 엔드포인트 활성화 여부 신속 확인 (403이면 6개월 불필요 호출 방지)
    st0, items0, msg0 = _fetch_month(active_url, ymds[0])
    if st0 != "00" and len(urls) > 1:
        active_url = urls[1]
        st0, items0, msg0 = _fetch_month(active_url, ymds[0])

    if st0 != "00":
        return {
            "success": False,
            "property_type": property_type,
            "deal_type": rtms_deal,
            "count": 0,
            "rows": [],
            "summary": "",
            "avg_price_text": "",
            "avg_per_sqm_text": "",
            "notice": (
                f"{property_type} {rtms_deal} 실거래가 API 대기 중 ({msg0}). "
                "공공데이터포털(data.go.kr)에서 활용신청 후 승인되면 자동 연동됩니다."
            ),
        }

    all_items.extend(items0)
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_fetch_month, active_url, ymd) for ymd in ymds[1:]]
        for fut in as_completed(futs):
            _, sub_items, sub_msg = fut.result()
            if sub_items:
                all_items.extend(sub_items)
            elif sub_msg:
                last_notice = sub_msg

    # 동일 단지명 우선 필터링 (단독/다가구는 동일 동 전체)
    matched = all_items
    scope_label = f"{target_dong or '해당 구'} 전체"
    if complex_clean and property_type != "단독·다가구·상가주택":
        same_c = [
            it
            for it in all_items
            if complex_clean in re.sub(r"\s+", "", it["단지/유형"])
            or re.sub(r"\s+", "", it["단지/유형"]) in complex_clean
        ]
        if same_c:
            matched = same_c
            scope_label = f"동일 단지({target_complex})"

    # 유사 면적 필터 (±25% 이내, 충분한 표본이 있을 때)
    if target_area_sqm > 0 and len(matched) > 8:
        sim_area = [
            it
            for it in matched
            if it["_area"] > 0 and abs(it["_area"] - target_area_sqm) <= target_area_sqm * 0.25
        ]
        if len(sim_area) >= 3:
            matched = sim_area
            scope_label += f" · 유사면적({target_area_sqm:.0f}㎡±25%)"

    matched.sort(key=lambda x: x["계약일"], reverse=True)

    if not matched:
        return {
            "success": True,
            "property_type": property_type,
            "deal_type": rtms_deal,
            "count": 0,
            "scope_label": scope_label,
            "rows": [],
            "summary": f"최근 {months}개월 내 {scope_label} {property_type} {deal_type} 신고 거래 없음",
            "avg_price_text": "거래 없음",
            "avg_per_sqm_text": "-",
            "notice": last_notice,
        }

    amts = [it["_amt"] for it in matched if it["_amt"] > 0]
    avg_amt = int(round(sum(amts) / len(amts))) if amts else 0
    min_amt = min(amts) if amts else 0
    max_amt = max(amts) if amts else 0

    if rtms_deal == "매매":
        per_sqms = [it["_per_sqm"] for it in matched if it["_per_sqm"] > 0]
        avg_psq = int(round(sum(per_sqms) / len(per_sqms))) if per_sqms else 0
        avg_price_text = _format_manwon_korean(avg_amt)
        avg_per_sqm_text = f"{avg_psq:,}만원/㎡" if avg_psq > 0 else "-"
        summary = (
            f"최근 {months}개월 {scope_label} {len(matched)}건 · 평균 {avg_price_text} "
            f"(최저 {_format_manwon_korean(min_amt)} ~ 최고 {_format_manwon_korean(max_amt)}"
            + (f", 평균 {avg_per_sqm_text}" if avg_psq > 0 else "")
            + ")"
        )
    else:
        rents = [it["_rent"] for it in matched]
        avg_rent = int(round(sum(rents) / len(rents))) if rents else 0
        avg_price_text = (
            f"전세 평균 {_format_manwon_korean(avg_amt)}"
            if avg_rent == 0
            else f"{_format_manwon_korean(avg_amt)} / 월 {avg_rent:,}만원"
        )
        avg_per_sqm_text = "-"
        summary = f"최근 {months}개월 {scope_label} {len(matched)}건 · 평균 {avg_price_text}"

    display_rows = [
        {
            "계약일": it["계약일"],
            "단지/유형": it["단지/유형"],
            "면적(㎡)": it["면적(㎡)"],
            "층": it["층"],
            "실거래가": it["실거래가"],
            "㎡당 단가": it["㎡당 단가"],
        }
        for it in matched[:12]
    ]

    return {
        "success": True,
        "property_type": property_type,
        "deal_type": rtms_deal,
        "count": len(matched),
        "scope_label": scope_label,
        "rows": display_rows,
        "summary": summary,
        "avg_price_text": avg_price_text,
        "avg_per_sqm_text": avg_per_sqm_text,
        "notice": "",
    }


# -----------------------------------------------------------------------------
# 4. 주거분석 통합 외부 API 오케스트레이터 (병렬 실행)
# -----------------------------------------------------------------------------
def run_residential_external_analysis(
    kakao_api_key: str,
    data_go_kr_key: str,
    property_type: str,
    deal_type: str,
    jibun_address: str,
    road_address: str = "",
    html_location: str = "",
    pnu_19: str = "",
    complex_name: str = "",
    area_sqm: float = 0.0,
    has_land_pdf: bool = False,
    vworld_api_key: str = "",
) -> dict[str, Any]:
    """주거 매물의 좌표·학군·생활인프라·버스·인구/연령·건축HUB 스펙·토지이용·국토부 실거래가를 병렬 조회합니다."""
    geocode = geocode_address_kakao(
        kakao_api_key=kakao_api_key,
        jibun_address=jibun_address,
        road_address=road_address,
        fallback_address=html_location,
    )

    effective_pnu = (
        pnu_19
        if len(re.sub(r"\D", "", pnu_19 or "")) == 19
        else str(geocode.get("derived_pnu") or "")
    )
    lawd_cd = (
        effective_pnu[:5]
        if len(effective_pnu) >= 5
        else str(geocode.get("b_code") or "")[:5]
    )

    living_infra: dict[str, Any] = {"success": False, "infra_rows": [], "schools": {}}
    bus_stops: dict[str, Any] = {"success": False, "count_300m": None, "count_500m": None, "major_names": []}
    region_info: dict[str, Any] = {"success": False}
    population: dict[str, Any] = {"success": False, "stats": None}
    age_population: dict[str, Any] = {"success": False, "stats": None, "rows": [], "summary": ""}
    building_specs: dict[str, Any] = {"success": False, "specs": None}
    building_info_auto: Optional[dict[str, Any]] = None
    land_use_auto: Optional[dict[str, Any]] = None
    real_transactions: dict[str, Any] = {"success": False, "rows": [], "count": 0, "summary": ""}

    if geocode["success"] and geocode["x"] is not None and geocode["y"] is not None:
        x_val = float(geocode["x"])
        y_val = float(geocode["y"])
        with ThreadPoolExecutor(max_workers=9) as ex:
            fut_infra = ex.submit(fetch_residential_living_infra, kakao_api_key, x_val, y_val)
            fut_bus = ex.submit(fetch_bus_stops_nearby, data_go_kr_key, kakao_api_key, x_val, y_val)
            fut_region = ex.submit(fetch_admin_region_kakao, kakao_api_key, x_val, y_val)
            fut_specs = (
                ex.submit(fetch_residential_building_specs, data_go_kr_key, effective_pnu)
                if effective_pnu
                else None
            )
            fut_bld_auto = (
                ex.submit(fetch_building_ledger_summary_by_pnu, data_go_kr_key, effective_pnu)
                if effective_pnu
                else None
            )
            fut_land = (
                ex.submit(fetch_land_use_by_pnu, data_go_kr_key, effective_pnu, None, vworld_api_key)
                if not has_land_pdf and effective_pnu
                else None
            )

            region_info = fut_region.result()
            dong_for_rtms = str(region_info.get("dong") or "")
            if not lawd_cd and region_info.get("b_code"):
                lawd_cd = str(region_info["b_code"])[:5]

            if fut_specs is not None:
                building_specs = fut_specs.result()
            auto_complex = complex_name.strip() or str(
                ((building_specs or {}).get("specs") or {}).get("건물명") or ""
            ).strip()

            fut_pop = ex.submit(fetch_admin_dong_population, data_go_kr_key, region_info)
            fut_age = ex.submit(fetch_admin_dong_age_population, data_go_kr_key, region_info)
            fut_rtms = ex.submit(
                fetch_real_transactions,
                data_go_kr_key,
                property_type,
                deal_type,
                lawd_cd,
                dong_for_rtms,
                auto_complex,
                area_sqm,
                6,
            )

            living_infra = fut_infra.result()
            bus_stops = fut_bus.result()
            population = fut_pop.result()
            age_population = fut_age.result()
            real_transactions = fut_rtms.result()
            if fut_bld_auto is not None:
                building_info_auto = fut_bld_auto.result()
            if fut_land is not None:
                land_use_auto = fut_land.result()

    return {
        "geocode": geocode,
        "living_infra": living_infra,
        "bus_stops": bus_stops,
        "region": region_info,
        "population": population,
        "age_population": age_population,
        "building_specs": building_specs,
        "building_info_auto": building_info_auto,
        "land_use_auto": land_use_auto,
        "real_transactions": real_transactions,
    }
