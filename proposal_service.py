from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFont, ImageOps

# -----------------------------------------------------------------------------
# A4 150 DPI 고해상도 캔버스 및 디자인 시스템 (참조 브리핑 카드 스타일)
# -----------------------------------------------------------------------------
CANVAS_W = 1240
CANVAS_H = 1754
MARGIN_X = 64

COLOR_BG = "#FFFFFF"
COLOR_NAVY = "#1B365D"
COLOR_BLUE = "#2563EB"
COLOR_TEXT = "#1E293B"
COLOR_MUTED = "#64748B"
COLOR_CARD_BG = "#F6F8FB"
COLOR_ROW_ALT = "#F8FAFC"
COLOR_BORDER = "#D5DDE8"
COLOR_DIVIDER = "#E2E8F0"

# 한글 폰트 탐색 경로 (Linux Streamlit Cloud: fonts-nanum / Windows: Malgun Gothic)
FONT_REGULAR_CANDIDATES = [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    r"C:\Windows\Fonts\malgun.ttf",
    r"C:\Windows\Fonts\NanumGothic.ttf",
]
FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    r"C:\Windows\Fonts\malgunbd.ttf",
    r"C:\Windows\Fonts\NanumGothicBold.ttf",
    r"C:\Windows\Fonts\malgun.ttf",
]


def _sanitize_no_pyeong(text: str) -> str:
    """고객제안서 내 비법정 단위('평')가 포함되지 않도록 ㎡ 표현으로 정리합니다."""
    if not text:
        return ""
    cleaned = re.sub(r"\(\s*약?\s*\d+(?:\.\d+)?\s*평(?:대|형)?\s*\)", "", str(text))
    cleaned = re.sub(r"평당", "㎡당", cleaned)
    cleaned = re.sub(r"평수", "면적(㎡)", cleaned)
    cleaned = re.sub(
        r"(\d+(?:\.\d+)?)\s*평(?:대|형|수|짜리)?",
        lambda m: f"약 {float(m.group(1)) * 3.305785:.1f}㎡",
        cleaned,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = FONT_BOLD_CANDIDATES if bold else FONT_REGULAR_CANDIDATES
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: Any) -> float:
    bbox = draw.textbbox((0, 0), text, font=font)
    return float(bbox[2] - bbox[0])


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    max_width: int,
    max_lines: int = 3,
) -> list[str]:
    """한글/영문 텍스트를 픽셀 폭에 맞춰 자연스럽게 줄바꿈합니다."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ["-"]

    lines: list[str] = []
    current = ""
    for ch in clean:
        candidate = current + ch
        if _text_width(draw, candidate, font) <= max_width:
            current = candidate
        else:
            if current:
                # 어절 중간 줄바꿈을 줄이기 위해 마지막 공백 탐색
                last_sp = current.rfind(" ")
                if last_sp > len(current) * 0.55:
                    lines.append(current[:last_sp].strip())
                    current = (current[last_sp:].strip() + ch).lstrip()
                else:
                    lines.append(current.strip())
                    current = ch.lstrip()
            else:
                lines.append(ch)
                current = ""

            if len(lines) >= max_lines:
                break

    if current and len(lines) < max_lines:
        lines.append(current.strip())
    elif current and len(lines) == max_lines:
        last = lines[-1]
        while last and _text_width(draw, last + "…", font) > max_width:
            last = last[:-1]
        lines[-1] = last.rstrip(" ,·/") + "…"

    return lines or ["-"]


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    radius: int,
    fill: str,
    outline: Optional[str] = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _to_nominal_summary(text: str, max_chars: int = 62) -> str:
    """서술형 문장을 제안서용 간결한 개조식 요약 문구로 다듬고 내부 대장 헤더/구분선을 제거합니다."""
    if not text:
        return ""
    s = _sanitize_no_pyeong(text)
    # 내부 대장 구분선/태그 차단
    if "===" in s or "등록 대장" in s or "기본 접수 정보" in s:
        return ""
    s = re.sub(r"[=─━\-]{3,}", " ", s)
    s = re.sub(r"#[가-힣A-Za-z0-9_]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()

    # 첫 문장 위주로 핵심만 추출
    sentences = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+", s) if seg.strip()]
    core = sentences[0] if sentences else s

    # 서술형 어미를 간결한 개조식(명사형)으로 정리
    replacements = [
        (r"에\s*해당하므로\s*", " — "),
        (r"해야\s*합니다\.?$", " 필수"),
        (r"확인해야\s*합니다\.?$", " 확인 필수"),
        (r"필요합니다\.?$", " 필요"),
        (r"권장합니다\.?$", " 권장"),
        (r"적합합니다\.?$", " 적합"),
        (r"유리합니다\.?$", " 유리"),
        (r"우수합니다\.?$", " 우수"),
        (r"가능합니다\.?$", " 가능"),
        (r"입지입니다\.?$", " 입지"),
        (r"상권입니다\.?$", " 상권"),
        (r"매물입니다\.?$", " 매물"),
        (r"집중되어\s*있습니다\.?$", " 집중"),
        (r"형성되어\s*있습니다\.?$", " 형성"),
        (r"위치해\s*있습니다\.?$", " 인접"),
        (r"위치합니다\.?$", " 인접"),
        (r"결합합니다\.?$", " 결합"),
        (r"존재합니다\.?$", " 존재"),
        (r"입니다\.?$", ""),
        (r"습니다\.?$", ""),
        (r"됩니다\.?$", ""),
    ]
    for pat, rep in replacements:
        core = re.sub(pat, rep, core)
    core = re.sub(r"\s+", " ", core).strip(" .·,")

    if len(core) > max_chars:
        cut = core[:max_chars]
        last_sp = cut.rfind(" ")
        if last_sp >= int(max_chars * 0.65):
            core = cut[:last_sp].rstrip(" ,·/—-")
        else:
            core = cut.rstrip(" ,·/—-")
    return core


def _build_concise_summary_rows(
    report: dict[str, Any],
    fac_map: dict[str, Any],
    nearest_station: str,
    bus_info: dict[str, Any],
    res_500: dict[str, Any],
    pop_info: dict[str, Any],
    region_info: dict[str, Any],
    sorted_stores: list[dict[str, Any]],
    area_ex: str,
    actual_use: str,
) -> list[tuple[str, str]]:
    """1장 제안서 하단 박스용 개조식(라벨 + 1줄 요약) 4~5개 항목을 구성합니다."""
    ai_bullets = [
        _sanitize_no_pyeong(x)
        for x in (report.get("제안서용_핵심요약_5줄") or [])
        if str(x).strip() and "===" not in str(x)
    ]
    if len(ai_bullets) >= 3:
        parsed_rows: list[tuple[str, str]] = []
        default_labels = ["교통·입지", "배후·수요", "동선 시너지", "추천 전략", "계약 전 체크"]
        for idx, line in enumerate(ai_bullets[:5]):
            clean_line = line.lstrip("•-▪ ").strip()
            if ":" in clean_line and clean_line.index(":") <= 14:
                lbl, body = clean_line.split(":", 1)
                lbl = lbl.strip()
                body = _to_nominal_summary(body.strip(), max_chars=125)
            else:
                lbl = default_labels[idx] if idx < len(default_labels) else "핵심 포인트"
                body = _to_nominal_summary(clean_line, max_chars=125)
            if body:
                parsed_rows.append((lbl, body))
        if parsed_rows:
            return parsed_rows

    # 구버전 저장본 등 제안서용_핵심요약_5줄이 없는 경우 구조화 데이터 기반 자동 개조식 요약 생성
    rows: list[tuple[str, str]] = []

    # 1) 교통·입지
    t_parts: list[str] = []
    if nearest_station and nearest_station != "인근 역 확인":
        t_parts.append(nearest_station)
    if bus_info.get("success"):
        t_parts.append(f"300m 버스정류장 {bus_info.get('count_300m', 0)}개소(500m {bus_info.get('count_500m', 0)}개소)")
    hp8 = fac_map.get("병원 (HP8)")
    ac5 = fac_map.get("학원 (AC5)")
    if hp8 and int(hp8.get("반경 300m", 0)) > 0:
        t_parts.append(f"병원 {hp8['반경 300m']}개")
    if ac5 and int(ac5.get("반경 300m", 0)) > 0:
        t_parts.append(f"학원 {ac5['반경 300m']}개")
    if t_parts:
        rows.append(("교통·입지", " · ".join(t_parts) + " 인접 핵심 집객 입지"))
    else:
        rows.append(("교통·입지", _to_nominal_summary(report.get("핵심_상권_유형", ""), 70)))

    # 2) 배후·수요
    b_parts: list[str] = []
    if pop_info.get("success") and pop_info.get("stats"):
        ps = pop_info["stats"]
        dong_nm = region_info.get("dong") or "행정동"
        b_parts.append(f"{dong_nm} {int(ps.get('총_인구수', 0)):,}명(세대당 {ps.get('세대당_인구', 0)}명)")
    tot_u = int(res_500.get("total_residential_units", 0))
    if tot_u > 0:
        b_parts.append(
            f"500m 주거 {res_500.get('complex_count', 0)}개 단지(실측 {tot_u:,}세대·호)"
        )
    if b_parts:
        rows.append(("배후·수요", " · ".join(b_parts) + " — 안정적 고정 배후"))
    else:
        rows.append(("배후·수요", _to_nominal_summary(report.get("수요_공급_갭_분석", ""), 72)))

    # 3) 상권·시너지
    top_s = [
        f"{str(r['업종']).split('(')[0]}({int(r.get('반경 300m', 0))})"
        for r in sorted_stores[:3]
        if int(r.get("반경 300m", 0)) > 0
    ]
    syn_short = _to_nominal_summary(report.get("업종_동선_시너지_분석", ""), 50)
    if top_s and syn_short:
        rows.append(("동선 시너지", f"300m {', '.join(top_s)} 밀집 → {syn_short}"))
    elif syn_short:
        rows.append(("동선 시너지", syn_short))

    # 4) 추천 전략 (raw field_memo 대신 정제된 현장_핵심_포인트 + TOP 3 활용)
    top_names = [
        _sanitize_no_pyeong(b.get("업종명", ""))
        for b in (report.get("추천_업종_TOP3") or [])[:2]
        if b.get("업종명")
    ]
    site_pt = _to_nominal_summary(report.get("현장_핵심_포인트", ""), 36)
    strat_bits = [f"전용 {area_ex}({actual_use.split('(')[0]})"]
    if top_names:
        strat_bits.append(f"{' · '.join(top_names)} 입점 권장")
    if site_pt:
        strat_bits.append(site_pt)
    rows.append(("추천 전략", " — ".join(strat_bits)))

    # 5) 계약 전 체크
    risks = [
        _to_nominal_summary(rk, 38)
        for rk in (report.get("리스크_체크사항") or [])[:2]
        if _to_nominal_summary(rk, 38)
    ]
    if risks:
        rows.append(("계약 전 체크", " · ".join(risks)))

    return rows[:5]


def _crop_cover_image(photo_bytes: bytes, target_w: int, target_h: int) -> Optional[Image.Image]:
    """업로드된 대표 사진을 지정 영역 비율에 맞게 중앙 크롭합니다."""
    try:
        img = Image.open(io.BytesIO(photo_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
        return ImageOps.fit(img, (target_w, target_h), method=Image.Resampling.LANCZOS)
    except Exception:
        return None


def _extract_utility_summary(
    parking_str: str,
    field_memo: str,
    report: dict[str, Any],
) -> str:
    """매물 메모·주차·리포트에서 화장실/주차장/전기/수도/가스 정보를 추출해 간결한 1~2줄 요약으로 반환합니다."""
    blob = "\n".join(
        str(x or "")
        for x in (
            field_memo,
            report.get("현장_핵심_포인트"),
            " ".join(str(b.get("필수_시설_체크포인트", "")) for b in (report.get("추천_업종_TOP3") or [])),
        )
    )

    # 1) 화장실
    if re.search(r"내부\s*화장실|화장실\s*내부|전용\s*화장실", blob):
        toilet = "내부"
    elif re.search(r"외부\s*화장실|공용\s*화장실", blob):
        toilet = "외부(공용)"
    elif "화장실" in blob:
        toilet = "있음"
    else:
        toilet = "확인필요"

    # 2) 주차장
    pk = (parking_str or "").strip()
    if pk and pk not in ("미기재", "-", "0", "0대", "없음", "불가"):
        parking = pk if "주차" not in pk else pk.replace("주차", "").strip()
    elif re.search(r"주차\s*용이|주차\s*가능|주차장\s*완비", blob):
        parking = "가능"
    elif re.search(r"주차\s*불가|주차\s*없음", blob):
        parking = "불가"
    else:
        parking = "확인필요"

    # 3) 전기
    m_kw = re.search(r"(\d+(?:\.\d+)?)\s*kW\s*↑?", blob, re.IGNORECASE)
    if m_kw:
        elec = f"{m_kw.group(1)}kW" + ("↑" if "↑" in m_kw.group(0) or "이상" in blob else "")
    elif re.search(r"삼상\s*전기|3상\s*전기", blob):
        elec = "3상"
    elif "전기" in blob:
        elec = "인입"
    else:
        elec = "확인필요"

    # 4) 수도
    if re.search(r"상수도|급배수|급수|수도\s*인입|수도\s*연결|수도\s*가능|수도\s*완비", blob):
        water = "인입"
    elif "수도" in blob:
        water = "있음"
    else:
        water = "확인필요"

    # 5) 가스
    if re.search(r"도시\s*가스", blob):
        gas = "도시가스"
    elif re.search(r"LPG|엘피지", blob, re.IGNORECASE):
        gas = "LPG"
    elif re.search(r"가스\s*없음|가스\s*미인입", blob):
        gas = "없음"
    elif "가스" in blob or "까스" in blob:
        gas = "인입"
    else:
        gas = "확인필요"

    return f"화장실 {toilet} · 주차 {parking} · 전기 {elec} · 수도 {water} · 가스 {gas}"


def _extract_public_item_no(parsed_result: dict[str, Any], field_memo: str = "") -> str:
    internal = (parsed_result or {}).get("internal_info") or {}
    raw = str(internal.get("관리_매물번호") or "").strip()
    if not raw or raw in ("없음", "미기재", "-", "null", "None"):
        m = re.search(
            r"(?:관리\s*매물번호|매물번호|물건번호)\s*[:：]?\s*([#A-Za-z0-9가-힣_\-]+)",
            field_memo or "",
        )
        raw = m.group(1).strip() if m else ""
    cleaned = re.sub(r"^[#\s]+", "", raw).strip()
    return "" if cleaned in ("", "없음", "미기재", "-", "null", "None") else cleaned


def _format_key_money_and_maint(key_money_str: str, maint_str: str) -> tuple[str, str]:
    """고객제안서 KPI 2번 카드용으로 권리금을 강조하고 0원 관리비는 '관리비 없음'으로 정리합니다."""
    km = (key_money_str or "").strip()
    if km in ("", "미기재", "-"):
        km_display = "권리금 문의"
    elif km in ("없음", "무", "무권리") or re.fullmatch(r"0(?:\.0+)?\s*(?:만\s*)?원?", km):
        km_display = "무권리"
    else:
        km_display = km

    mt = (maint_str or "").strip()
    mt_compact = re.sub(r"\s+", "", mt)
    if mt in ("", "미기재", "-"):
        mt_display = "관리비: 별도 확인"
    elif (
        mt in ("없음", "무", "관리비 없음", "관리비없음")
        or re.fullmatch(r"(?:월)?0(?:\.0+)?(?:만)?원?(?:\([^)]*\))?", mt_compact)
    ):
        mt_display = "관리비 없음"
    elif mt.startswith("관리비"):
        mt_display = mt
    else:
        mt_display = f"관리비: {mt}"

    return km_display, mt_display


def _first_valid(*values: Any, default: str = "미기재") -> str:
    """빈 값이나 '미기재', '-' 등을 제외하고 첫 번째 유효한 문자열을 반환합니다."""
    invalid = {"", "미기재", "-", "없음", "해당 없음", "null", "N/A", "None"}
    for val in values:
        s = str(val or "").strip()
        if s and s not in invalid:
            return s
    return default


def generate_customer_proposal_files(
    parsed_result: dict[str, Any],
    stage2_result: Optional[dict[str, Any]],
    report: dict[str, Any],
    field_memo: str = "",
    photo_bytes: Optional[bytes] = None,
) -> tuple[bytes, bytes]:
    """카톡 전송용 1장(A4) 고객제안서를 생성해 (jpg_bytes, pdf_bytes)를 반환합니다."""
    html_info = parsed_result.get("html_info") or {}
    ledger = parsed_result.get("building_ledger") or {}
    land_pdf = parsed_result.get("land_use_plan")
    land_auto = (stage2_result or {}).get("land_use_auto") or {}
    effective_land = land_pdf if land_pdf else (land_auto.get("land_use_plan") or {})
    geocode = (stage2_result or {}).get("geocode") or {}
    bld_auto = ((stage2_result or {}).get("building_info_auto") or {}).get("info") or {}

    facilities_rows = ((stage2_result or {}).get("facilities") or {}).get("rows") or []
    stores_info = (stage2_result or {}).get("commercial_stores") or {}
    store_rows = stores_info.get("rows") or []
    backdrop = (stage2_result or {}).get("precision_backdrop") or {}
    res_500 = backdrop.get("residential_500m") or {}
    bus_info = backdrop.get("bus_stops") or {}
    pop_info = backdrop.get("population") or {}
    age_pop_info = backdrop.get("age_population") or {}
    anchor_info = backdrop.get("anchor_brands") or {}
    region_info = backdrop.get("region") or {}

    # 핵심 텍스트 정규화 ('평' 단위 배제 · '미기재' 시 카카오 좌표/건축HUB/매물 텍스트 자동 폴백)
    title_addr = _sanitize_no_pyeong(
        _first_valid(
            ledger.get("지번주소"),
            bld_auto.get("지번주소"),
            geocode.get("jibun_address"),
            ledger.get("도로명주소"),
            bld_auto.get("도로명주소"),
            geocode.get("road_address"),
            geocode.get("matched_address"),
            html_info.get("소재지"),
            default="상가 매물",
        )
    )
    road_addr = _sanitize_no_pyeong(
        _first_valid(
            ledger.get("도로명주소"),
            bld_auto.get("도로명주소"),
            geocode.get("road_address"),
            ledger.get("지번주소"),
            geocode.get("jibun_address"),
            html_info.get("소재지"),
            default="-",
        )
    )
    area_ex = _sanitize_no_pyeong(_first_valid(html_info.get("전용면적"), default="미기재"))
    area_ct = _sanitize_no_pyeong(_first_valid(html_info.get("계약면적"), default="미기재"))
    floor_str = _sanitize_no_pyeong(_first_valid(html_info.get("해당층_총층"), default="미기재"))
    deposit_str = _sanitize_no_pyeong(_first_valid(html_info.get("보증금"), default="문의"))
    rent_str = _sanitize_no_pyeong(_first_valid(html_info.get("월세"), default="문의"))
    maint_str = _sanitize_no_pyeong(_first_valid(html_info.get("관리비"), default="미기재"))
    key_money_str = _sanitize_no_pyeong(_first_valid(html_info.get("권리금"), default="미기재"))
    parking_str = _sanitize_no_pyeong(_first_valid(html_info.get("주차대수"), default="미기재"))
    actual_use = _sanitize_no_pyeong(
        _first_valid(
            ledger.get("실제_건축물용도"),
            bld_auto.get("실제_건축물용도"),
            html_info.get("표기된_건축물용도"),
            default="미기재",
        )
    )
    approval_date = _sanitize_no_pyeong(
        _first_valid(
            ledger.get("사용승인일"),
            bld_auto.get("사용승인일"),
            html_info.get("사용승인일"),
            default="미기재",
        )
    )
    structure = _sanitize_no_pyeong(
        _first_valid(
            ledger.get("주구조"),
            bld_auto.get("주구조"),
            default="미기재",
        )
    )
    zoning = _sanitize_no_pyeong(_first_valid(effective_land.get("용도지역"), default="확인 필요"))
    district_unit = _sanitize_no_pyeong(effective_land.get("지구단위계획구역_여부") or "해당 없음")

    # 캔버스 초기화
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), COLOR_BG)
    draw = ImageDraw.Draw(canvas)

    # 폰트 셋
    f_eyebrow = _load_font(20, bold=True)
    f_title = _load_font(38, bold=True)
    f_badge_lbl = _load_font(17, bold=False)
    f_badge_val = _load_font(26, bold=True)
    f_kpi_lbl = _load_font(17, bold=False)
    f_kpi_val = _load_font(26, bold=True)
    f_kpi_sub = _load_font(16, bold=False)
    f_sec = _load_font(22, bold=True)
    f_th = _load_font(18, bold=True)
    f_td = _load_font(17, bold=False)
    f_td_b = _load_font(17, bold=True)
    f_bullet_b = _load_font(18, bold=True)
    f_bullet = _load_font(17, bold=False)
    f_footer = _load_font(15, bold=False)

    content_w = CANVAS_W - MARGIN_X * 2
    y = 38

    # -------------------------------------------------------------------------
    # 1. 상단 헤더 (Eyebrow + 메인 주소 타이틀 + 우측 네이비 임대조건·설비 배지)
    # -------------------------------------------------------------------------
    util_text = _extract_utility_summary(parking_str, field_memo, report)
    f_badge_util = _load_font(13, bold=False)

    badge_w = 410
    util_lines = _wrap_text(draw, util_text, f_badge_util, badge_w - 24, max_lines=2)
    badge_h = 98 if len(util_lines) == 1 else 112
    badge_x = CANVAS_W - MARGIN_X - badge_w
    _draw_rounded_rect(
        draw,
        (badge_x, y, badge_x + badge_w, y + badge_h),
        radius=10,
        fill=COLOR_NAVY,
    )
    badge_lbl = "임대 조건 (보증금 / 월세)"
    bl_w = _text_width(draw, badge_lbl, f_badge_lbl)
    draw.text((badge_x + (badge_w - bl_w) / 2, y + 10), badge_lbl, fill="#CBD5E1", font=f_badge_lbl)

    rent_badge_text = f"{deposit_str} / {rent_str}"
    val_font = f_badge_val
    if _text_width(draw, rent_badge_text, val_font) > badge_w - 24:
        val_font = _load_font(21, bold=True)
    bv_w = _text_width(draw, rent_badge_text, val_font)
    draw.text((badge_x + (badge_w - bv_w) / 2, y + 34), rent_badge_text, fill="#FFFFFF", font=val_font)

    draw.line((badge_x + 14, y + 68, badge_x + badge_w - 14, y + 68), fill="#334E7B", width=1)
    for ui, ul in enumerate(util_lines):
        uw = _text_width(draw, ul, f_badge_util)
        draw.text((badge_x + (badge_w - uw) / 2, y + 73 + ui * 17), ul, fill="#E2E8F0", font=f_badge_util)

    pub_item_no = _extract_public_item_no(parsed_result, field_memo)
    eyebrow_txt = (
        f"상가 입지·상권 통합 브리핑  |  매물번호 {pub_item_no}"
        if pub_item_no
        else "상가 입지·상권 통합 브리핑"
    )
    draw.text((MARGIN_X, y + 4), eyebrow_txt, fill=COLOR_BLUE, font=f_eyebrow)
    title_max_w = badge_x - MARGIN_X - 20
    title_font = f_title
    for t_sz in (34, 30, 26, 22):
        if _text_width(draw, title_addr, title_font) <= title_max_w:
            break
        title_font = _load_font(t_sz, bold=True)
    title_fit = _wrap_text(draw, title_addr, title_font, title_max_w, max_lines=2)
    for ti, tl in enumerate(title_fit):
        draw.text((MARGIN_X, y + 34 + ti * 32), tl, fill=COLOR_NAVY, font=title_font)

    y += badge_h + 12
    draw.line((MARGIN_X, y, CANVAS_W - MARGIN_X, y), fill=COLOR_NAVY, width=3)
    y += 12

    # -------------------------------------------------------------------------
    # 2. 4개 핵심 KPI 요약 카드 (참조 이미지와 동일한 4열 구성 · 2줄 보조문구 지원)
    # -------------------------------------------------------------------------
    card_gap = 16
    card_w = (content_w - card_gap * 3) // 4
    card_h = 124

    # 교통·인구 요약값 추출
    fac_map = {str(r.get("집객시설", "")): r for r in facilities_rows}
    sw8 = fac_map.get("지하철역 (SW8)")
    nearest_station = "인근 역 확인"
    if sw8 and (sw8.get("반경 500m", 0) or 0) > 0:
        nearest_station = str(sw8.get("주요 명칭 (가까운 순)", "")).split(",")[0].strip()
    elif bus_info.get("success"):
        nearest_station = f"버스정류장 {bus_info.get('count_300m', 0)}개소"

    tot_units = int(res_500.get("total_residential_units", 0))
    complex_cnt = int(res_500.get("complex_count", 0))
    if tot_units > 0:
        res_main = f"{tot_units:,}세대·호"
        res_sub = f"500m 내 {complex_cnt}개 단지 확인"
    elif complex_cnt > 0:
        res_main = f"{complex_cnt}개 단지"
        res_sub = "반경 500m 주거단지"
    else:
        res_main = "상업 중심지"
        res_sub = "반경 500m 주거 확인"

    if pop_info.get("success") and pop_info.get("stats"):
        ps = pop_info["stats"]
        pop_main = f"{int(ps.get('총_인구수', 0)):,}명"
        dong_nm = region_info.get("dong") or "행정동"
        if age_pop_info.get("success") and age_pop_info.get("stats"):
            aps = age_pop_info["stats"]
            pop_sub = f"{dong_nm} · 20~30대 {aps.get('20_30대_비중', 0)}% · 40~50대 {aps.get('40_50대_비중', 0)}%"
        else:
            bus_txt = f" · 버스 {bus_info.get('count_300m', 0)}개" if bus_info.get("success") else ""
            pop_sub = f"{dong_nm} {int(ps.get('총_세대수', 0)):,}세대{bus_txt}"
    else:
        pop_main = _wrap_text(draw, nearest_station, f_kpi_val, card_w - 28, max_lines=1)[0]
        pop_sub = (
            f"버스 300m {bus_info.get('count_300m', 0)}개 / 500m {bus_info.get('count_500m', 0)}개"
            if bus_info.get("success")
            else "핵심 교통·집객 입지"
        )

    km_display, mt_display = _format_key_money_and_maint(key_money_str, maint_str)

    kpi_cards = [
        ("전용면적 / 층수", area_ex, f"{floor_str} · 계약 {area_ct}"),
        ("권리금 / 관리비", km_display, mt_display),
        ("반경 500m 배후 주거", res_main, res_sub),
        ("행정동 인구 / 연령", pop_main, pop_sub),
    ]

    for idx, (k_lbl, k_val, k_sub) in enumerate(kpi_cards):
        cx = MARGIN_X + idx * (card_w + card_gap)
        _draw_rounded_rect(
            draw,
            (cx, y, cx + card_w, y + card_h),
            radius=8,
            fill=COLOR_CARD_BG,
            outline=COLOR_BORDER,
            width=1,
        )
        draw.text((cx + 16, y + 12), k_lbl, fill=COLOR_MUTED, font=f_kpi_lbl)
        vf = f_kpi_val
        if _text_width(draw, k_val, vf) > card_w - 30:
            vf = _load_font(21, bold=True)
        if _text_width(draw, k_val, vf) > card_w - 30:
            vf = _load_font(18, bold=True)
        val_line = _wrap_text(draw, k_val, vf, card_w - 30, max_lines=1)[0]
        draw.text((cx + 16, y + 39), val_line, fill=COLOR_NAVY, font=vf)
        sub_lines = _wrap_text(draw, k_sub, f_kpi_sub, card_w - 30, max_lines=2)
        for si, sl in enumerate(sub_lines):
            draw.text((cx + 16, y + 75 + si * 20), sl, fill=COLOR_MUTED, font=f_kpi_sub)

    y += card_h + 18

    # -------------------------------------------------------------------------
    # 3. 중단 좌/우 분할: (선택) 대표 사진 + 물건 기본 개요 표 (줄바꿈 지원 · 잘림 방지)
    # -------------------------------------------------------------------------
    photo_img = _crop_cover_image(photo_bytes, 300, 226) if photo_bytes else None
    table_x = MARGIN_X + 324 if photo_img is not None else MARGIN_X
    table_w = content_w - 324 if photo_img is not None else content_w

    draw.text((table_x, y), "물건 기본 개요", fill=COLOR_NAVY, font=f_sec)
    ty = y + 30
    draw.line((table_x, ty, table_x + table_w, ty), fill=COLOR_NAVY, width=2)

    overview_rows = [
        ("도로명 주소", road_addr),
        ("실제 건축물 용도", actual_use),
        ("용도지역", zoning),
        ("전용 / 계약면적", f"전용 {area_ex} / 계약 {area_ct}"),
        ("해당층 / 주차대수", f"{floor_str} / 주차 {parking_str}"),
        ("사용승인일 / 주구조", f"{approval_date} / {structure}"),
    ]
    lbl_col_w = 195
    cur_ty = ty
    for r_lbl, r_val in overview_rows:
        val_lines = _wrap_text(draw, r_val, f_td, table_w - lbl_col_w - 22, max_lines=2)
        rh = 38 if len(val_lines) == 1 else 56
        ry1 = cur_ty
        ry2 = ry1 + rh
        draw.rectangle((table_x, ry1, table_x + lbl_col_w, ry2), fill=COLOR_CARD_BG)
        draw.rectangle((table_x + lbl_col_w, ry1, table_x + table_w, ry2), fill=COLOR_BG)
        draw.line((table_x, ry2, table_x + table_w, ry2), fill=COLOR_DIVIDER, width=1)
        lbl_top = ry1 + (rh - 20) // 2
        draw.text((table_x + 12, lbl_top), r_lbl, fill=COLOR_TEXT, font=f_td_b)
        val_top = ry1 + 9 if len(val_lines) == 1 else ry1 + 7
        for vi, vl in enumerate(val_lines):
            draw.text((table_x + lbl_col_w + 12, val_top + vi * 21), vl, fill=COLOR_TEXT, font=f_td)
        cur_ty = ry2

    if photo_img is not None:
        photo_card_h = max(258, cur_ty - y)
        photo_fit = _crop_cover_image(photo_bytes, 300, photo_card_h - 34) if photo_bytes else photo_img
        _draw_rounded_rect(
            draw,
            (MARGIN_X, y, MARGIN_X + 306, y + photo_card_h),
            radius=8,
            fill=COLOR_CARD_BG,
            outline=COLOR_BORDER,
            width=1,
        )
        if photo_fit is not None:
            canvas.paste(photo_fit, (MARGIN_X + 3, y + 3))
        cap = "매물 대표 외관/내부"
        cw = _text_width(draw, cap, f_kpi_sub)
        draw.text((MARGIN_X + (306 - cw) / 2, y + photo_card_h - 26), cap, fill=COLOR_MUTED, font=f_kpi_sub)

    y = max(y + 262 if photo_img is not None else cur_ty, cur_ty) + 18

    # -------------------------------------------------------------------------
    # 4. 상권·입지 핵심 데이터 표 (반경 300m·500m·1,000m 업종 분포 + 집객·교통·앵커 전체)
    # -------------------------------------------------------------------------
    src_note = stores_info.get("source_label") or "상권 데이터"
    draw.text((MARGIN_X, y), f"상권·입지 핵심 현황 ({src_note})", fill=COLOR_NAVY, font=f_sec)
    y += 30

    # 상위 6개 핵심 업종을 좌/우 2단(3행 × 2블록) 컴팩트 표로 배치
    sorted_stores = sorted(
        store_rows,
        key=lambda r: int(r.get("반경 300m", 0)),
        reverse=True,
    )[:6]
    while len(sorted_stores) < 6:
        sorted_stores.append({"업종": "-", "반경 300m": 0, "반경 500m": 0, "반경 1,000m": 0})

    half_gap = 16
    half_w = (content_w - half_gap) // 2
    hdr_h = 36
    s_row_h = 35

    for block_idx in (0, 1):
        bx = MARGIN_X + block_idx * (half_w + half_gap)
        draw.rectangle((bx, y, bx + half_w, y + hdr_h), fill=COLOR_NAVY)
        cols = [("업종", 10), ("300m", 245), ("500m", 340), ("1,000m", 435)]
        for c_lbl, offset in cols:
            draw.text((bx + offset, y + 8), c_lbl, fill="#FFFFFF", font=f_th)

        slice_rows = sorted_stores[block_idx * 3 : (block_idx + 1) * 3]
        for idx, srow in enumerate(slice_rows):
            ry1 = y + hdr_h + idx * s_row_h
            ry2 = ry1 + s_row_h
            bg = COLOR_BG if idx % 2 == 0 else COLOR_ROW_ALT
            draw.rectangle((bx, ry1, bx + half_w, ry2), fill=bg)
            draw.line((bx, ry2, bx + half_w, ry2), fill=COLOR_DIVIDER, width=1)
            cat_short = _wrap_text(draw, str(srow.get("업종", "-")), f_td_b, 225, max_lines=1)[0]
            draw.text((bx + 10, ry1 + 7), cat_short, fill=COLOR_TEXT, font=f_td_b)
            draw.text((bx + 245, ry1 + 7), f"{int(srow.get('반경 300m', 0)):,}개", fill=COLOR_TEXT, font=f_td)
            draw.text((bx + 340, ry1 + 7), f"{int(srow.get('반경 500m', 0)):,}개", fill=COLOR_TEXT, font=f_td)
            draw.text((bx + 435, ry1 + 7), f"{int(srow.get('반경 1,000m', 0)):,}개", fill=COLOR_TEXT, font=f_td)

    y += hdr_h + s_row_h * 3 + 10

    # 핵심 집객·교통·앵커·연령대 멀티라인 카드 (잘림 0% — 2~3줄 자동 확장)
    fac_row_items: list[tuple[str, str]] = []

    traffic_parts: list[str] = []
    if sw8 and (sw8.get("반경 500m", 0) or 0) > 0:
        traffic_parts.append(f"지하철 {nearest_station}")
    if bus_info.get("success"):
        traffic_parts.append(
            f"버스정류장 300m {bus_info.get('count_300m', 0)}개 / 500m {bus_info.get('count_500m', 0)}개"
        )
    for code_key, short_lbl in [
        ("병원 (HP8)", "병원"),
        ("학원 (AC5)", "학원"),
        ("학교 (SC4)", "학교"),
        ("편의점 (CS2)", "편의점"),
        ("대형마트 (MT1)", "대형마트"),
    ]:
        f_item = fac_map.get(code_key)
        if not f_item:
            continue
        cnt300 = int(f_item.get("반경 300m", 0) or 0)
        cnt500 = int(f_item.get("반경 500m", 0) or 0)
        if cnt300 > 0:
            traffic_parts.append(f"{short_lbl} {cnt300}개(300m)")
        elif cnt500 > 0:
            traffic_parts.append(f"{short_lbl} {cnt500}개(500m)")
    fac_row_items.append(
        ("교통·집객", " · ".join(traffic_parts) if traffic_parts else "인근 교통·집객 데이터 확인 중")
    )

    anchor_age_parts: list[str] = []
    if anchor_info.get("success") and anchor_info.get("brands_500m"):
        b_list = anchor_info.get("brands_300m") or anchor_info.get("brands_500m") or []
        b_rad = "300m" if anchor_info.get("brands_300m") else "500m"
        b_cnt = (
            int(anchor_info.get("count_300m", 0))
            if anchor_info.get("brands_300m")
            else int(anchor_info.get("count_500m", 0))
        )
        anchor_age_parts.append(f"앵커({b_rad} {b_cnt}개): {', '.join(b_list[:5])}")
    if age_pop_info.get("success") and age_pop_info.get("summary"):
        anchor_age_parts.append(f"연령 비중: {age_pop_info['summary']}")
    if anchor_age_parts:
        fac_row_items.append(("앵커·연령", "  |  ".join(anchor_age_parts)))

    f_tag = _load_font(15, bold=True)
    tag_w = 88
    tag_h = 24
    fac_val_x = MARGIN_X + 14 + tag_w + 12
    fac_val_w = (CANVAS_W - MARGIN_X - 16) - fac_val_x

    fac_wrapped_blocks: list[tuple[str, list[str], int]] = []
    fac_box_inner_h = 12
    for tag_lbl, row_text in fac_row_items:
        w_lines = _wrap_text(draw, row_text, f_kpi_sub, fac_val_w, max_lines=3)
        blk_h = max(tag_h + 4, len(w_lines) * 22 + 4)
        fac_wrapped_blocks.append((tag_lbl, w_lines, blk_h))
        fac_box_inner_h += blk_h + 6
    fac_box_h = fac_box_inner_h + 4

    _draw_rounded_rect(
        draw,
        (MARGIN_X, y, CANVAS_W - MARGIN_X, y + fac_box_h),
        radius=8,
        fill=COLOR_CARD_BG,
        outline=COLOR_BORDER,
        width=1,
    )
    fy = y + 10
    for f_idx, (tag_lbl, w_lines, blk_h) in enumerate(fac_wrapped_blocks):
        _draw_rounded_rect(
            draw,
            (MARGIN_X + 14, fy, MARGIN_X + 14 + tag_w, fy + tag_h),
            radius=5,
            fill="#E6EEF8",
        )
        tw = _text_width(draw, tag_lbl, f_tag)
        draw.text((MARGIN_X + 14 + (tag_w - tw) / 2, fy + 3), tag_lbl, fill=COLOR_NAVY, font=f_tag)
        for li, wl in enumerate(w_lines):
            draw.text((fac_val_x, fy + 2 + li * 22), wl, fill=COLOR_TEXT, font=f_kpi_sub)
        fy += blk_h + 6
        if f_idx < len(fac_wrapped_blocks) - 1:
            draw.line((MARGIN_X + 14, fy - 4, CANVAS_W - MARGIN_X - 14, fy - 4), fill=COLOR_DIVIDER, width=1)

    y += fac_box_h + 18

    # -------------------------------------------------------------------------
    # 5. 데이터 기반 추천 업종 TOP 3 표 (윗줄: 업종·타깃·인허가 / 아랫줄: 추천 이유)
    # -------------------------------------------------------------------------
    draw.text((MARGIN_X, y), "데이터 기반 추천 업종 TOP 3 및 추천 이유", fill=COLOR_NAVY, font=f_sec)
    y += 30

    draw.rectangle((MARGIN_X, y, CANVAS_W - MARGIN_X, y + hdr_h), fill=COLOR_NAVY)
    draw.text((MARGIN_X + 16, y + 8), "순위", fill="#FFFFFF", font=f_th)
    draw.text((MARGIN_X + 95, y + 8), "추천 업종", fill="#FFFFFF", font=f_th)
    draw.text((MARGIN_X + 375, y + 8), "핵심 타깃 · 인허가 및 시설 적합성  /  하단: 추천 이유", fill="#FFFFFF", font=f_th)
    y += hdr_h

    f_reason_tag = _load_font(14, bold=True)
    f_meta = _load_font(15, bold=False)
    f_reason = _load_font(16, bold=False)
    r_tag_w = 74
    r_tag_h = 22

    top3_list = (report.get("추천_업종_TOP3") or [])[:3]
    for idx, biz in enumerate(top3_list):
        rank_txt = f"TOP {biz.get('순위', idx + 1)}"
        biz_name = _sanitize_no_pyeong(biz.get("업종명", ""))

        # 윗줄 우측: 핵심 타깃 + 인허가/시설 핵심 정보 (기타 내용)
        target_raw = _sanitize_no_pyeong(biz.get("핵심_타깃층", ""))
        permit_raw = _sanitize_no_pyeong(
            biz.get("인허가_적합성") or biz.get("인허가_및_시설_체크포인트") or ""
        )
        fac_chk_raw = _sanitize_no_pyeong(biz.get("필수_시설_체크포인트", ""))
        meta_bits: list[str] = []
        if target_raw:
            meta_bits.append(f"타깃: {_to_nominal_summary(target_raw, max_chars=34)}")
        if permit_raw:
            meta_bits.append(f"인허가: {_to_nominal_summary(permit_raw, max_chars=38)}")
        elif fac_chk_raw:
            meta_bits.append(f"체크: {_to_nominal_summary(fac_chk_raw, max_chars=38)}")
        meta_text = "  |  ".join(meta_bits) if meta_bits else "입지·인허가 적합 업종"

        # 아랫줄: 추천 이유 (상권 데이터 기반 추천_사유 + 면적·수익성 적합성 전체 표시)
        reason_main = _sanitize_no_pyeong(biz.get("추천_사유", "")).rstrip(" .·")
        profit_part = _sanitize_no_pyeong(biz.get("수익성_및_면적_적합성", ""))
        profit_clean = _to_nominal_summary(profit_part, max_chars=56).rstrip(" .·") if profit_part else ""
        reason_parts = [p for p in (reason_main, profit_clean) if p]
        reason_full = " · ".join(reason_parts) if reason_parts else "상권 수요 및 입지 조건 기반 추천"

        name_lines = _wrap_text(draw, biz_name, f_td_b, 264, max_lines=2)
        meta_lines = _wrap_text(draw, meta_text, f_meta, content_w - 390, max_lines=2)
        top_line_cnt = max(len(name_lines), len(meta_lines), 1)
        top_block_h = top_line_cnt * 20 + 6

        reason_x = MARGIN_X + 95 + r_tag_w + 10
        reason_max_w = (CANVAS_W - MARGIN_X - 16) - reason_x
        reason_lines = _wrap_text(draw, reason_full, f_reason, reason_max_w, max_lines=2)
        reason_block_h = max(r_tag_h + 2, len(reason_lines) * 20 + 2)

        rh = 8 + top_block_h + 5 + reason_block_h + 8

        bg = COLOR_BG if idx % 2 == 0 else COLOR_ROW_ALT
        draw.rectangle((MARGIN_X, y, CANVAS_W - MARGIN_X, y + rh), fill=bg)
        draw.line((MARGIN_X, y + rh, CANVAS_W - MARGIN_X, y + rh), fill=COLOR_BORDER, width=1)

        # 윗줄: 순위 배지 + 업종명 + 타깃·인허가 메타
        top_y = y + 8
        draw.text((MARGIN_X + 16, top_y), rank_txt, fill=COLOR_BLUE, font=f_td_b)
        for li, nl in enumerate(name_lines):
            draw.text((MARGIN_X + 95, top_y + li * 20), nl, fill=COLOR_NAVY, font=f_td_b)
        for li, ml in enumerate(meta_lines):
            draw.text((MARGIN_X + 375, top_y + 1 + li * 20), ml, fill=COLOR_MUTED, font=f_meta)

        # 윗줄/아랫줄 미세 구분선
        sub_y = top_y + top_block_h
        draw.line((MARGIN_X + 95, sub_y - 2, CANVAS_W - MARGIN_X - 16, sub_y - 2), fill=COLOR_DIVIDER, width=1)

        # 아랫줄: [추천 이유] 배지 + 구체적 추천 사유
        r_y = sub_y + 3
        _draw_rounded_rect(
            draw,
            (MARGIN_X + 95, r_y, MARGIN_X + 95 + r_tag_w, r_y + r_tag_h),
            radius=5,
            fill="#DBEAFE",
        )
        rtw = _text_width(draw, "추천 이유", f_reason_tag)
        draw.text((MARGIN_X + 95 + (r_tag_w - rtw) / 2, r_y + 3), "추천 이유", fill=COLOR_NAVY, font=f_reason_tag)
        for li, rl in enumerate(reason_lines):
            draw.text((reason_x, r_y + 1 + li * 20), rl, fill=COLOR_TEXT, font=f_reason)

        y += rh

    y += 16

    # -------------------------------------------------------------------------
    # 6. 하단 핵심 입지·상권 분석 요약 박스 (A4 하단까지 균형 배치 · 빈칸 최소화)
    # -------------------------------------------------------------------------
    footer_y = CANVAS_H - 60
    max_box_bottom = footer_y - 18

    summary_rows = _build_concise_summary_rows(
        report=report,
        fac_map=fac_map,
        nearest_station=nearest_station,
        bus_info=bus_info,
        res_500=res_500,
        pop_info=pop_info,
        region_info=region_info,
        sorted_stores=sorted_stores,
        area_ex=area_ex,
        actual_use=actual_use,
    )

    f_pill = _load_font(15, bold=True)
    pill_w = 124
    pill_h = 28
    text_x = MARGIN_X + 24 + pill_w + 16
    max_text_w = (CANVAS_W - MARGIN_X - 22) - text_x

    available_box_h = max(165, max_box_bottom - y)
    header_pad = 54
    bottom_pad = 14

    # 남은 세로 공간에 맞춰 5개 요약 항목이 절대 잘리거나 누락되지 않도록 자동 조절
    rendered_rows: list[tuple[str, list[str], int]] = []
    chosen_bullet_font = _load_font(17, bold=False)
    chosen_line_h = 24
    for font_sz, line_h, line_cap, min_gap in (
        (17, 24, 2, 10),
        (16, 22, 2, 8),
        (16, 22, 1, 6),
    ):
        cand_font = _load_font(font_sz, bold=False)
        tmp_rows: list[tuple[str, list[str], int]] = []
        tot_h = header_pad + bottom_pad
        fits_all = True
        for r_lbl, r_body in summary_rows:
            wrapped = _wrap_text(draw, r_body, cand_font, max_text_w, max_lines=line_cap)
            row_block_h = max(pill_h + 4, len(wrapped) * line_h + 4)
            if tot_h + row_block_h + min_gap > available_box_h:
                fits_all = False
                break
            tmp_rows.append((r_lbl, wrapped, row_block_h))
            tot_h += row_block_h + min_gap
        if fits_all or (font_sz == 16 and line_cap == 1):
            rendered_rows = tmp_rows
            chosen_bullet_font = cand_font
            chosen_line_h = line_h
            break

    # 하단 빈칸 없이 A4 끝선까지 깔끔하게 맞추고 내부 행 간격을 균등 분배
    box_h = available_box_h
    total_content_h = sum(r[2] for r in rendered_rows)
    row_cnt = len(rendered_rows)
    if row_cnt > 1:
        free_space = max(0, (box_h - header_pad - bottom_pad) - total_content_h)
        row_gap = min(24, max(6, free_space // (row_cnt - 1)))
    else:
        row_gap = 10

    _draw_rounded_rect(
        draw,
        (MARGIN_X, y, CANVAS_W - MARGIN_X, y + box_h),
        radius=10,
        fill=COLOR_CARD_BG,
        outline=COLOR_BORDER,
        width=1,
    )
    draw.rounded_rectangle(
        (MARGIN_X, y, MARGIN_X + 8, y + box_h),
        radius=4,
        fill=COLOR_NAVY,
    )

    draw.text((MARGIN_X + 24, y + 15), "핵심 입지 및 상권 분석 요약", fill=COLOR_NAVY, font=f_sec)

    used_inner_h = total_content_h + row_gap * max(0, row_cnt - 1)
    extra_top = max(0, ((box_h - header_pad - bottom_pad) - used_inner_h) // 2)
    by = y + header_pad + min(extra_top, 12)

    for idx_r, (r_lbl, wrapped, row_block_h) in enumerate(rendered_rows):
        pill_x = MARGIN_X + 24
        pill_bg = "#FEE2E2" if "체크" in r_lbl else "#E6EEF8"
        pill_fg = "#991B1B" if "체크" in r_lbl else COLOR_NAVY
        _draw_rounded_rect(
            draw,
            (pill_x, by, pill_x + pill_w, by + pill_h),
            radius=6,
            fill=pill_bg,
        )
        lw = _text_width(draw, r_lbl, f_pill)
        draw.text((pill_x + (pill_w - lw) / 2, by + 5), r_lbl, fill=pill_fg, font=f_pill)

        for wi, wl in enumerate(wrapped):
            draw.text((text_x, by + 3 + wi * chosen_line_h), wl, fill=COLOR_TEXT, font=chosen_bullet_font)

        by += row_block_h + row_gap
        if idx_r < row_cnt - 1:
            div_y = by - row_gap // 2 - 2
            draw.line((MARGIN_X + 24, div_y, CANVAS_W - MARGIN_X - 22, div_y), fill=COLOR_DIVIDER, width=1)

    # -------------------------------------------------------------------------
    # 7. 푸터 (유의사항 + 작성일)
    # -------------------------------------------------------------------------
    draw.line((MARGIN_X, footer_y - 12, CANVAS_W - MARGIN_X, footer_y - 12), fill=COLOR_DIVIDER, width=1)
    draw.text(
        (MARGIN_X, footer_y),
        "※ 건축물대장 세부 용도·인허가·권리관계는 계약 전 등기부·대장 최종 확인 필요",
        fill=COLOR_MUTED,
        font=f_footer,
    )
    date_str = f"작성일: {datetime.now().strftime('%Y. %m. %d.')}"
    dw = _text_width(draw, date_str, f_footer)
    draw.text((CANVAS_W - MARGIN_X - dw, footer_y), date_str, fill=COLOR_MUTED, font=f_footer)

    # JPG 및 1페이지 A4 PDF 바이트 생성
    jpg_buf = io.BytesIO()
    canvas.save(jpg_buf, format="JPEG", quality=94, subsampling=0)
    jpg_bytes = jpg_buf.getvalue()

    pdf_buf = io.BytesIO()
    canvas.save(pdf_buf, format="PDF", resolution=150.0)
    pdf_bytes = pdf_buf.getvalue()

    return jpg_bytes, pdf_bytes
