from __future__ import annotations

import io
import json
import re
from datetime import datetime
from typing import Any, Optional

from google import genai
from google.genai import types
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from proposal_service import (
    CANVAS_H,
    CANVAS_W,
    COLOR_BG,
    COLOR_BLUE,
    COLOR_BORDER,
    COLOR_CARD_BG,
    COLOR_DIVIDER,
    COLOR_MUTED,
    COLOR_NAVY,
    COLOR_ROW_ALT,
    COLOR_TEXT,
    MARGIN_X,
    _crop_cover_image,
    _draw_rounded_rect,
    _extract_public_item_no,
    _first_valid,
    _format_key_money_and_maint,
    _load_font,
    _sanitize_no_pyeong,
    _text_width,
    _to_nominal_summary,
    _wrap_text,
)
from report_service import GEMINI_FALLBACK_MODELS, GEMINI_MODEL_NAME, _trim_sentence


# -----------------------------------------------------------------------------
# 1. 주거 분석 AI Pydantic 스키마
# -----------------------------------------------------------------------------
class ResidentialTargetItem(BaseModel):
    순위: int = Field(description="추천 순위 (1, 2, 3)")
    추천_타깃: str = Field(
        description="추천 거주자 또는 투자자 유형 (예: 초품아 실거주 3040 신혼·학부모, 역세권 직장인 1~2인 가구, 안정 월세 수익형 투자자)"
    )
    핵심_생활_포인트: str = Field(
        description="해당 타깃에게 어필되는 학군·교통·생활권·주차·연식·수익성 핵심 포인트 (1줄)"
    )
    추천_사유: str = Field(
        description="학군(초품아), 교통(지하철·버스), 생활 인프라, 실거래가 시세, 면적(㎡) 및 임대조건 데이터에 근거한 구체적 추천 이유"
    )
    체크포인트: str = Field(
        description="대출·등기·관리비·주차·임대차 만기·수리상태 등 계약 전 핵심 확인사항"
    )


class ResidentialReportResult(BaseModel):
    핵심_입지_유형: str = Field(
        description="매물의 주거 입지 성격을 한 줄로 규정 (예: 사상역 도보권·초품아 생활밀착 아파트)"
    )
    블로그_도입부_요약: str = Field(
        description="황금터잡이 신소장으로서 주거 매물의 가장 강력한 실거주·투자 포인트를 1~2줄로 요약 (과장 금지, 평 단위 금지)"
    )
    입지_생활권_진단_3줄: list[str] = Field(
        min_length=3,
        max_length=3,
        description="학군(초·중·고/초품아), 교통(지하철·버스), 생활편의(마트·병원·공원)·연령대 데이터 기반 핵심 3줄 진단",
    )
    시세_및_가치_분석: str = Field(
        description="최근 실거래가(제공 시), 연식·주차·전용면적(㎡), 매매가/전월세 조건 및 (상가·다가구주택인 경우) 수익성 분석"
    )
    추천_타깃_TOP3: list[ResidentialTargetItem] = Field(
        min_length=3,
        max_length=3,
        description="이 주거 매물에 가장 잘 맞는 실거주자·투자자 타깃 TOP 3 및 추천 사유",
    )
    계약전_확인사항: list[str] = Field(
        default_factory=list,
        description="권리관계, 건축물대장 용도·위반여부, 대출·전세보증보험, 주차·누수·관리비 등 계약 전 확인 포인트",
    )
    신소장_총평: str = Field(
        description="사상 참좋은부동산 황금터잡이 신소장의 팩트 중심 비즈니스·주거 컨설팅 총평 (2~3문장)"
    )
    블로그_해시태그_5개: list[str] = Field(default_factory=list)
    블로그_후보_제목_3개: list[str] = Field(default_factory=list)
    당근_후보_제목_3개: list[str] = Field(default_factory=list)
    현장_핵심_포인트: str = Field(
        default="",
        description="현장 메모에서 내부 관리번호(#...), 구분선(===), 연락처를 제거하고 고객 공개 가능한 핵심 컨디션·채광·옵션·수리 강점만 1줄(60자 이내)로 정제한 요약",
    )
    제안서용_핵심요약_5줄: list[str] = Field(
        default_factory=list,
        description=(
            "1장 주거 고객제안서 하단 박스용 개조식(명사형 종결) 핵심 요약 5줄. "
            "반드시 '라벨: 핵심 수치 및 결론' 형식으로 각 줄 55~72자 이내 작성. "
            "서술형('~입니다', '~습니다') 금지, 평 단위 금지."
        ),
    )


def _sanitize_recursive(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_no_pyeong(obj)
    if isinstance(obj, list):
        return [_sanitize_recursive(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_recursive(v) for k, v in obj.items()}
    return obj


# -----------------------------------------------------------------------------
# 2. Gemini 주거 종합 분석 호출 (429/404/503 자동 모델 전환)
# -----------------------------------------------------------------------------
def generate_residential_ai_report(
    api_key: str,
    property_type: str,
    deal_type: str,
    parsed_result: dict[str, Any],
    stage2_result: Optional[dict[str, Any]],
    field_memo: str = "",
    res_checklist: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    client = genai.Client(api_key=api_key)

    html_info = parsed_result.get("html_info") or {}
    ledger = parsed_result.get("building_ledger") or {}
    land_pdf = parsed_result.get("land_use_plan")
    land_auto = (stage2_result or {}).get("land_use_auto") or {}
    effective_land = land_pdf if land_pdf else (land_auto.get("land_use_plan") or {})

    s2 = stage2_result or {}
    infra = s2.get("living_infra") or {}
    bus = s2.get("bus_stops") or {}
    pop = s2.get("population") or {}
    age_pop = s2.get("age_population") or {}
    specs = (s2.get("building_specs") or {}).get("specs") or {}
    rtms = s2.get("real_transactions") or {}

    context_payload = {
        "주거_매물_구분": {"유형": property_type, "거래": deal_type},
        "매물_기본_조건": html_info,
        "건축물대장_정보": ledger,
        "건축HUB_단지_건물스펙": specs,
        "토지이용_용도지역": effective_land.get("용도지역", "확인 필요"),
        "학군_및_생활인프라": {
            "초품아_여부": infra.get("chopuma", False),
            "학교_현황": infra.get("schools", {}),
            "최단_지하철역": infra.get("nearest_subway", ""),
            "주요_인프라": infra.get("infra_rows", []),
        },
        "버스정류장_TAGO": {
            "300m": bus.get("count_300m"),
            "500m": bus.get("count_500m"),
            "주요명칭": bus.get("major_names", []),
        },
        "행정동_인구_및_연령": {
            "인구통계": pop.get("stats"),
            "연령대_비중": age_pop.get("summary") or age_pop.get("notice"),
        },
        "국토부_최근_6개월_실거래가": {
            "조회성공": rtms.get("success", False),
            "요약": rtms.get("summary") or rtms.get("notice"),
            "최근_사례": (rtms.get("rows") or [])[:6],
        },
        "현장_주거_체크리스트": res_checklist or {},
        "현장_메모_및_인터뷰": field_memo.strip() or "입력 없음",
    }

    system_instruction = (
        "당신은 부산 사상구 덕포동 '사상 참좋은부동산'의 주거·상가 전문 공인중개사 '황금터잡이 신소장'입니다.\n"
        "[필수 작성 원칙]\n"
        "1. 과장('최고의 대박', '무조건 오른다' 등)을 배제하고 데이터와 팩트 중심의 신뢰감 있는 전문가 어조로 작성하세요.\n"
        "2. 비법정 단위 '평'(예: 24평, 30평대, 평당)은 단 한 번도 쓰지 마세요. 모든 면적은 반드시 제곱미터(㎡)로만 표기하세요.\n"
        "3. 지구단위계획구역 내용은 불필요하므로 언급하지 마세요.\n"
        "4. 학군(초·중·고 거리 및 초품아 여부), 교통(지하철·버스정류장), 생활권(마트·병원·어린이집·공원), "
        "세대당 주차대수·연식, 행정동 연령대 비중, 최근 6개월 국토부 실거래가(제공 시)를 구체적 수치로 반영하세요.\n"
        "5. 단독·다가구·상가주택인 경우 대지·연면적(㎡)과 임대현황(보증금·월세) 기반 실거주+수익형 활용 가치를 함께 분석하세요.\n"
        "6. 사무소 주소·등록번호·전화번호 블록, 내부 관리번호(#...), 구분선(===), "
        "그리고 임대인·임차인 이름·전화번호·통신사·출입 비밀번호·내부 상담 기록은 절대 노출하지 마세요.\n"
        "7. 제안서용_핵심요약_5줄은 짧은 개조식('라벨: 핵심 수치 → 결론', 55~72자) 5개로 작성하세요."
    )

    prompt = (
        "아래 주거 매물의 서류·학군·교통·생활권·건물스펙·실거래가·현장 메모 데이터를 종합해 "
        "지정된 JSON 스키마로 주거 통합 분석 리포트를 작성해 주세요.\n\n"
        f"{json.dumps(context_payload, ensure_ascii=False, indent=2)}"
    )

    response = None
    last_error: Optional[Exception] = None
    for model_name in GEMINI_FALLBACK_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                    response_mime_type="application/json",
                    response_schema=ResidentialReportResult,
                    thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                ),
            )
            break
        except Exception as exc:
            err_s = str(exc)
            if "400" in err_s or "INVALID_ARGUMENT" in err_s:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.2,
                            response_mime_type="application/json",
                            response_schema=ResidentialReportResult,
                        ),
                    )
                    break
                except Exception as exc2:
                    last_error = exc2
                    continue
            last_error = exc
            if any(k in err_s for k in ("404", "NOT_FOUND", "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
                continue
            raise

    if response is None:
        raise last_error or RuntimeError("Gemini API 호출에 실패했습니다.")

    parsed: Optional[ResidentialReportResult] = None
    if getattr(response, "parsed", None) is not None:
        if isinstance(response.parsed, ResidentialReportResult):
            parsed = response.parsed
        else:
            parsed = ResidentialReportResult.model_validate(response.parsed)
    if parsed is None:
        if not response.text:
            raise ValueError("Gemini API로부터 유효한 JSON 응답을 받지 못했습니다.")
        parsed = ResidentialReportResult.model_validate_json(response.text)

    return _sanitize_recursive(parsed.model_dump())


# -----------------------------------------------------------------------------
# 3. 공통 주거 컨텍스트 헬퍼
# -----------------------------------------------------------------------------
def _extract_res_context(
    property_type: str,
    deal_type: str,
    parsed_result: dict[str, Any],
    stage2_result: Optional[dict[str, Any]],
) -> dict[str, Any]:
    h = parsed_result.get("html_info") or {}
    raw_l = parsed_result.get("building_ledger") or {}
    s2 = stage2_result or {}
    geo = s2.get("geocode") or {}
    bld_auto = (s2.get("building_info_auto") or {}).get("info") or {}
    specs = (s2.get("building_specs") or {}).get("specs") or {}
    land_pdf = parsed_result.get("land_use_plan")
    land_auto = s2.get("land_use_auto") or {}
    effective_land = land_pdf if land_pdf else (land_auto.get("land_use_plan") or {})
    region = s2.get("region") or {}

    jibun = _first_valid(
        raw_l.get("지번주소"), specs.get("지번주소"), bld_auto.get("지번주소"), geo.get("jibun_address"), h.get("소재지")
    )
    road = _first_valid(
        raw_l.get("도로명주소"), specs.get("도로명주소"), bld_auto.get("도로명주소"), geo.get("road_address"), jibun
    )
    dong_only = _first_valid(
        f"{region.get('sido', '')} {region.get('sigungu', '')} {region.get('dong', '')}".strip(),
        jibun,
    )

    # 가격 문자열 구성 (매매가 vs 전세 vs 월세)
    dep = _first_valid(h.get("보증금"), default="문의")
    rent = _first_valid(h.get("월세"), default="")
    if deal_type == "매매":
        price_label = "매매 희망가"
        price_val = dep
    elif deal_type == "전세":
        price_label = "전세 보증금"
        price_val = dep
    else:
        price_label = "보증금 / 월세"
        price_val = f"{dep} / {rent}" if rent and rent != "미기재" else dep

    parking_str = _first_valid(h.get("주차대수"), default="")
    if not parking_str and specs.get("총_주차대수"):
        per_u = specs.get("세대당_주차대수")
        parking_str = (
            f"총 {specs['총_주차대수']}대 (세대당 {per_u}대)"
            if per_u
            else f"총 {specs['총_주차대수']}대"
        )
    parking_str = parking_str or "확인 필요"

    _, maint_clean = _format_key_money_and_maint("", str(h.get("관리비") or ""))
    return {
        "property_type": property_type,
        "deal_type": deal_type,
        "h": h,
        "jibun": jibun,
        "road": road,
        "dong_only": dong_only,
        "price_label": price_label,
        "price_val": price_val,
        "area_ex": _first_valid(h.get("전용면적"), default="미기재"),
        "area_ct": _first_valid(h.get("계약면적"), default="미기재"),
        "floor_str": _first_valid(h.get("해당층_총층"), default="미기재"),
        "maint_str": maint_clean,
        "actual_use": _first_valid(
            raw_l.get("실제_건축물용도"), specs.get("주용도"), bld_auto.get("실제_건축물용도"), h.get("표기된_건축물용도")
        ),
        "approval_date": _first_valid(
            raw_l.get("사용승인일"), specs.get("사용승인일"), bld_auto.get("사용승인일"), h.get("사용승인일")
        ),
        "structure": _first_valid(raw_l.get("주구조"), specs.get("주구조"), bld_auto.get("주구조")),
        "zoning": _first_valid(effective_land.get("용도지역"), default="확인 필요"),
        "parking_str": parking_str,
        "specs": specs,
        "infra": s2.get("living_infra") or {},
        "bus": s2.get("bus_stops") or {},
        "pop": s2.get("population") or {},
        "age_pop": s2.get("age_population") or {},
        "rtms": s2.get("real_transactions") or {},
        "region": region,
    }


# -----------------------------------------------------------------------------
# 4. 주거 ASDIE 3종 텍스트 (네이버블로그.txt / 네이버광고.txt / 당근광고.txt)
# -----------------------------------------------------------------------------
def build_residential_blog_text(
    property_type: str,
    deal_type: str,
    parsed_result: dict[str, Any],
    stage2_result: Optional[dict[str, Any]],
    report: dict[str, Any],
    field_memo: str = "",
) -> str:
    ctx = _extract_res_context(property_type, deal_type, parsed_result, stage2_result)
    infra = ctx["infra"]
    bus = ctx["bus"]
    pop = ctx["pop"]
    age_pop = ctx["age_pop"]
    specs = ctx["specs"]
    rtms = ctx["rtms"]
    top3 = report.get("추천_타깃_TOP3") or []

    lines: list[str] = []
    lines.append("안녕하세요. 부산 사상구 덕포동 '사상 참좋은부동산' 황금터잡이 신소장입니다.")
    lines.append(report.get("블로그_도입부_요약") or report.get("신소장_총평", ""))
    lines.append("")

    lines.append("## 1. 주거 매물 핵심 제원")
    lines.append("| 항목 | 내용 |")
    lines.append("| :--- | :--- |")
    pub_item_no = _extract_public_item_no(parsed_result, field_memo)
    if pub_item_no:
        lines.append(f"| 매물번호 | {pub_item_no} |")
    lines.append(f"| 매물 유형 / 거래 | {property_type} / {deal_type} |")
    lines.append(f"| 소재지 | {ctx['dong_only']} |")
    lines.append(f"| {ctx['price_label']} | {ctx['price_val']} ({ctx['maint_str']}) |")
    lines.append(f"| 전용면적 / 공급·계약면적 | 전용 {ctx['area_ex']} / 공급·계약 {ctx['area_ct']} |")
    lines.append(f"| 해당층 / 전체층 | {ctx['floor_str']} |")
    lines.append(f"| 건축물 용도 / 구조 | {ctx['actual_use']} / {ctx['structure']} |")
    lines.append(f"| 용도지역 / 사용승인일 | {ctx['zoning']} / {ctx['approval_date']} |")
    lines.append(f"| 주차 현황 | {ctx['parking_str']} |")
    if specs.get("총_세대_호수"):
        elv_txt = f" · 승강기 {specs['승강기_총수']}대" if specs.get("승강기_총수") else ""
        lines.append(f"| 단지·건물 규모 | 총 {specs['총_세대_호수']:,}세대·호{elv_txt} |")
    lines.append("")

    lines.append("## 2. 현장 사진 브리핑 (ASDIE 사진 작업 연동 위치)")
    lines.append("[📷 사진 삽입: 건물 외관 및 단지 전경 사진]")
    lines.append("- (ASDIE에서 외관 컨디션 및 진입 동선 요약 삽입)")
    lines.append("[📷 사진 삽입: 거실·채광 및 내부 구조 사진]")
    lines.append("- (ASDIE에서 채광·통풍·전용면적 체감 공간 요약 삽입)")
    lines.append("[📷 사진 삽입: 주방·욕실·옵션 및 수리 상태 사진]")
    lines.append("- (ASDIE에서 주방·욕실 관리 상태 및 옵션 요약 삽입)")
    lines.append("[📷 사진 삽입: 주차장 및 주변 생활권 전경 사진]")
    lines.append("- (ASDIE에서 주차 편의성 및 인근 학군·상권 동선 요약 삽입)")
    lines.append("")

    lines.append(f"## 3. 주거 입지 · 학군 · 생활권 정밀 분석 ({report.get('핵심_입지_유형', '')})")
    lines.append("### ① 입지·생활권 핵심 3줄 진단")
    for idx, diag in enumerate(report.get("입지_생활권_진단_3줄") or [], start=1):
        lines.append(f"{idx}. {diag}")
    lines.append("")

    lines.append("### ② 학군 · 교통 · 생활 인프라 데이터")
    for row in infra.get("infra_rows") or []:
        lines.append(f"- {row['생활 인프라']}: {row['개수']} ({row['주요 시설 (가까운 순)']})")
    if bus.get("success"):
        lines.append(
            f"- 버스정류장(TAGO): 반경 300m {bus.get('count_300m', 0)}개소 / 500m {bus.get('count_500m', 0)}개소 "
            f"(주요: {', '.join((bus.get('major_names') or [])[:4])})"
        )
    if pop.get("success") and pop.get("stats"):
        ps = pop["stats"]
        lines.append(
            f"- 행정동 인구 ({ps.get('행정동명', '')}): 총 {int(ps.get('총_인구수', 0)):,}명 / "
            f"{int(ps.get('총_세대수', 0)):,}세대 (세대당 {ps.get('세대당_인구', 0)}명)"
        )
    if age_pop.get("success") and age_pop.get("summary"):
        lines.append(f"- 행정동 연령대 비중: {age_pop['summary']}")
    lines.append("")

    lines.append("### ③ 시세 · 실거래가 및 가치 분석")
    if rtms.get("success") and rtms.get("rows"):
        lines.append(f"- 국토부 실거래가 요약: {rtms.get('summary', '')}")
        lines.append("| 계약일 | 단지/유형 | 면적(㎡) | 층 | 실거래가 | ㎡당 단가 |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
        for r in (rtms.get("rows") or [])[:6]:
            lines.append(
                f"| {r['계약일']} | {r['단지/유형']} | {r['면적(㎡)']} | {r['층']} | {r['실거래가']} | {r['㎡당 단가']} |"
            )
        lines.append("")
    lines.append(report.get("시세_및_가치_분석", ""))
    lines.append("")

    lines.append("## 4. 추천 실거주·투자 타깃 TOP 3 & 신소장 인사이트")
    for item in top3:
        lines.append(f"### [TOP {item.get('순위', '')}] {item.get('추천_타깃', '')}")
        lines.append(f"- **핵심 생활 포인트:** {item.get('핵심_생활_포인트', '')}")
        lines.append(f"- **추천 이유:** {item.get('추천_사유', '')}")
        lines.append(f"- **계약 전 체크:** {item.get('체크포인트', '')}")
        lines.append("")

    if report.get("계약전_확인사항"):
        lines.append("### 계약 전 필수 확인 사항")
        for ck in report["계약전_확인사항"]:
            lines.append(f"- {ck}")
        lines.append("")

    lines.append("### 황금터잡이 신소장 핵심 총평")
    lines.append(report.get("신소장_총평", ""))
    lines.append("")

    lines.append('항상 당신이 되어봅니다! 이상 "사상 참좋은부동산" 황금터잡이 신소장이었습니다')
    lines.append("")

    tags = [t if t.startswith("#") else f"#{t}" for t in (report.get("블로그_해시태그_5개") or [])[:5]]
    if tags:
        lines.append("### 네이버 블로그 해시태그 5개")
        lines.append(" ".join(tags))
        lines.append("")

    titles = (report.get("블로그_후보_제목_3개") or [])[:3]
    if titles:
        lines.append("### 네이버 블로그 상위 노출 후보 제목 3개")
        for idx, ttl in enumerate(titles, start=1):
            lines.append(f"{idx}. {ttl}")

    return _sanitize_no_pyeong("\n".join(lines).strip())


def build_residential_naver_ad_text(
    property_type: str,
    deal_type: str,
    parsed_result: dict[str, Any],
    stage2_result: Optional[dict[str, Any]],
    report: dict[str, Any],
    field_memo: str = "",
) -> str:
    ctx = _extract_res_context(property_type, deal_type, parsed_result, stage2_result)
    infra = ctx["infra"]
    bus = ctx["bus"]
    rtms = ctx["rtms"]
    top3 = report.get("추천_타깃_TOP3") or []

    lines: list[str] = []
    lines.append(f"■ {ctx['dong_only']} | {property_type} {deal_type} ({report.get('핵심_입지_유형', '')})")
    lines.append(report.get("블로그_도입부_요약") or report.get("신소장_총평", ""))
    lines.append("")

    lines.append("[1. 매물 기본 제원]")
    pub_item_no = _extract_public_item_no(parsed_result, field_memo)
    if pub_item_no:
        lines.append(f"- 매물번호: {pub_item_no}")
    lines.append(f"- 위치: {ctx['road']}")
    lines.append(f"- 가격조건: {ctx['price_label']} {ctx['price_val']} / {ctx['maint_str']}")
    lines.append(f"- 면적/층수: 전용 {ctx['area_ex']} (공급·계약 {ctx['area_ct']}) / {ctx['floor_str']}")
    lines.append(
        f"- 용도/연식/주차: {ctx['actual_use']} / 사용승인 {ctx['approval_date']} / {ctx['parking_str']}"
    )
    lines.append("")

    lines.append("[2. 학군 · 교통 · 생활 인프라 팩트]")
    if infra.get("nearest_subway"):
        lines.append(f"- 지하철: {infra['nearest_subway']}")
    if bus.get("success"):
        lines.append(
            f"- 버스정류장: 반경 300m {bus.get('count_300m', 0)}개소 / 500m {bus.get('count_500m', 0)}개소"
        )
    sc = infra.get("schools") or {}
    if sc.get("elementary"):
        cp_tag = " [초품아]" if sc.get("chopuma") else ""
        lines.append(f"- 초등학교: {', '.join(sc['elementary'][:2])}{cp_tag}")
    if sc.get("middle") or sc.get("high"):
        lines.append(f"- 중·고교: {', '.join((sc.get('middle') or [])[:2] + (sc.get('high') or [])[:2])}")
    cnts = infra.get("counts") or {}
    if cnts:
        lines.append(
            f"- 생활편의: 마트(1km) {cnts.get('mart_1km', 0)}개 · 병원(500m) {cnts.get('hospital_500m', 0)}개 · "
            f"어린이집(500m) {cnts.get('daycare_500m', 0)}개 · 공원(800m) {cnts.get('park_800m', 0)}개"
        )
    if rtms.get("success") and rtms.get("count", 0) > 0:
        lines.append(f"- 실거래 시세: {rtms.get('summary', '')}")
    lines.append("")

    lines.append("[3. 추천 실거주·투자 타깃 TOP 3]")
    for item in top3:
        lines.append(
            f"- TOP {item.get('순위', '')}. {item.get('추천_타깃', '')}: {_trim_sentence(item.get('추천_사유', ''), 85)}"
        )
    lines.append("")

    public_memo = (report.get("현장_핵심_포인트") or "").strip()
    if public_memo:
        lines.append("[4. 현장 특징 및 컨디션]")
        lines.append(f"- {public_memo}")
        lines.append("")

    if report.get("계약전_확인사항"):
        lines.append("[계약 전 확인 포인트]")
        for ck in (report.get("계약전_확인사항") or [])[:3]:
            lines.append(f"- {ck}")

    return _sanitize_no_pyeong("\n".join(lines).strip())


def build_residential_daangn_ad_text(
    property_type: str,
    deal_type: str,
    parsed_result: dict[str, Any],
    stage2_result: Optional[dict[str, Any]],
    report: dict[str, Any],
    field_memo: str = "",
) -> tuple[str, int]:
    ctx = _extract_res_context(property_type, deal_type, parsed_result, stage2_result)
    infra = ctx["infra"]
    bus = ctx["bus"]
    rtms = ctx["rtms"]
    sc = infra.get("schools") or {}
    cnts = infra.get("counts") or {}

    hook = _trim_sentence(report.get("블로그_도입부_요약") or report.get("핵심_입지_유형", ""), 68)
    public_memo = _trim_sentence((report.get("현장_핵심_포인트") or "").strip(), 72)

    def _assemble(reason_lim: int, comment_lim: int) -> str:
        pub_item_no = _extract_public_item_no(parsed_result, field_memo)
        body: list[str] = [
            f"🏠 {hook}",
            "",
            "■ 매물 기본 스펙",
            *( [f"• 매물번호: {pub_item_no}"] if pub_item_no else [] ),
            f"• 위치: {ctx['road']}",
            f"• 유형/조건: {property_type} {deal_type} · {ctx['price_val']} ({ctx['maint_str']})",
            f"• 면적/층수: 전용 {ctx['area_ex']} / {ctx['floor_str']}",
            f"• 주차/연식: {ctx['parking_str']} · 사용승인 {ctx['approval_date']}",
            "",
            "■ 입지·학군·생활권 강점",
        ]
        t_bits: list[str] = []
        if infra.get("nearest_subway"):
            t_bits.append(f"지하철 {infra['nearest_subway']}")
        if bus.get("success"):
            t_bits.append(f"버스 300m {bus.get('count_300m', 0)}개소")
        if t_bits:
            body.append(f"• 교통: {', '.join(t_bits)}")

        if sc.get("nearest_elem"):
            cp = " (초품아)" if sc.get("chopuma") else ""
            body.append(f"• 학군: {sc['nearest_elem']}{cp} · 학원(500m) {cnts.get('academy_500m', 0)}개")

        if cnts:
            body.append(
                f"• 생활권: 마트 {cnts.get('mart_1km', 0)}개 · 병원 {cnts.get('hospital_500m', 0)}개 · "
                f"어린이집 {cnts.get('daycare_500m', 0)}개 · 공원 {cnts.get('park_800m', 0)}개"
            )
        if rtms.get("success") and rtms.get("count", 0) > 0:
            body.append(f"• 최근 실거래: {_trim_sentence(rtms.get('summary', ''), 72)}")
        if public_memo:
            body.append(f"• 현장 강점: {public_memo}")

        body.append("")
        body.append("■ 이런 분께 추천합니다 (TOP 3)")
        for item in (report.get("추천_타깃_TOP3") or [])[:3]:
            body.append(
                f"{item.get('순위', '')}. {item.get('추천_타깃', '')} — {_trim_sentence(item.get('추천_사유', ''), reason_lim)}"
            )

        summary = _trim_sentence(report.get("신소장_총평", ""), comment_lim)
        if summary:
            body.append("")
            body.append(f"💡 {summary}")
        return _sanitize_no_pyeong("\n".join(body).strip())

    body_text = _assemble(52, 110)
    if len(body_text) > 940:
        body_text = _assemble(38, 85)
    if len(body_text) > 940:
        body_text = _assemble(28, 60)

    cand_titles = (report.get("당근_후보_제목_3개") or [])[:3]
    if not cand_titles:
        cand_titles = [
            f"{ctx['dong_only']} {property_type} {deal_type} 전용 {ctx['area_ex']}",
            f"{ctx['dong_only']} {ctx['price_val']} · {ctx['floor_str']} {property_type}",
            f"{ctx['dong_only']} 학군·교통 우수한 {property_type} {deal_type}",
        ]

    header_lines = ["[당근 광고 후보 제목 3개]"]
    for idx, t in enumerate(cand_titles, start=1):
        header_lines.append(f"{idx}. {t}")
    header_lines.append("")
    header_lines.append(f"[당근 광고 본문 — 공백 포함 {len(body_text)}자]")
    header_lines.append(body_text)

    return _sanitize_no_pyeong("\n".join(header_lines).strip()), len(body_text)


# -----------------------------------------------------------------------------
# 5. 주거용 카톡 1장(A4) 고객제안서 (JPG + PDF)
# -----------------------------------------------------------------------------
def generate_residential_proposal_files(
    property_type: str,
    deal_type: str,
    parsed_result: dict[str, Any],
    stage2_result: Optional[dict[str, Any]],
    report: dict[str, Any],
    field_memo: str = "",
    photo_bytes: Optional[bytes] = None,
) -> tuple[bytes, bytes]:
    ctx = _extract_res_context(property_type, deal_type, parsed_result, stage2_result)
    infra = ctx["infra"]
    bus = ctx["bus"]
    pop = ctx["pop"]
    age_pop = ctx["age_pop"]
    specs = ctx["specs"]
    rtms = ctx["rtms"]
    sc = infra.get("schools") or {}
    cnts = infra.get("counts") or {}

    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), COLOR_BG)
    draw = ImageDraw.Draw(canvas)

    f_eyebrow = _load_font(20, bold=True)
    f_title = _load_font(38, bold=True)
    f_badge_lbl = _load_font(17, bold=False)
    f_badge_val = _load_font(26, bold=True)
    f_kpi_lbl = _load_font(17, bold=False)
    f_kpi_val = _load_font(25, bold=True)
    f_kpi_sub = _load_font(16, bold=False)
    f_sec = _load_font(22, bold=True)
    f_th = _load_font(18, bold=True)
    f_td = _load_font(17, bold=False)
    f_td_b = _load_font(17, bold=True)
    f_footer = _load_font(15, bold=False)

    content_w = CANVAS_W - MARGIN_X * 2
    y = 38

    # 1. 상단 헤더
    badge_w, badge_h = 315, 82
    badge_x = CANVAS_W - MARGIN_X - badge_w
    _draw_rounded_rect(draw, (badge_x, y, badge_x + badge_w, y + badge_h), radius=10, fill=COLOR_NAVY)
    bl = f"{property_type} · {ctx['price_label']}"
    bl_w = _text_width(draw, bl, f_badge_lbl)
    draw.text((badge_x + (badge_w - bl_w) / 2, y + 12), bl, fill="#CBD5E1", font=f_badge_lbl)

    p_val = ctx["price_val"]
    vf = f_badge_val
    if _text_width(draw, p_val, vf) > badge_w - 24:
        vf = _load_font(21, bold=True)
    if _text_width(draw, p_val, vf) > badge_w - 24:
        vf = _load_font(18, bold=True)
    pv_w = _text_width(draw, p_val, vf)
    draw.text((badge_x + (badge_w - pv_w) / 2, y + 41), p_val, fill="#FFFFFF", font=vf)

    pub_item_no = _extract_public_item_no(parsed_result, field_memo)
    eyebrow_res = (
        f"참좋은주거분석 · {property_type} {deal_type} 브리핑  |  매물번호 {pub_item_no}"
        if pub_item_no
        else f"참좋은주거분석 · {property_type} {deal_type} 브리핑"
    )
    draw.text((MARGIN_X, y + 2), eyebrow_res, fill=COLOR_BLUE, font=f_eyebrow)
    title_addr = ctx["jibun"]
    title_max_w = badge_x - MARGIN_X - 24
    tf = f_title
    if _text_width(draw, title_addr, tf) > title_max_w:
        tf = _load_font(31, bold=True)
    if _text_width(draw, title_addr, tf) > title_max_w:
        tf = _load_font(26, bold=True)
    draw.text((MARGIN_X, y + 34), title_addr, fill=COLOR_NAVY, font=tf)

    y += badge_h + 14
    draw.line((MARGIN_X, y, CANVAS_W - MARGIN_X, y), fill=COLOR_NAVY, width=3)
    y += 14

    # 2. 4개 핵심 KPI 카드
    card_gap = 16
    card_w = (content_w - card_gap * 3) // 4
    card_h = 124

    # KPI 2: 주차 / 연식
    age_txt = f"{specs['연식_년차']}년차 ({ctx['approval_date']})" if specs.get("연식_년차") else f"승인 {ctx['approval_date']}"
    pk_main = f"세대당 {specs['세대당_주차대수']}대" if specs.get("세대당_주차대수") else ctx["parking_str"]

    # KPI 3: 실거래가 or 학군
    if rtms.get("success") and rtms.get("count", 0) > 0:
        kpi3_lbl = f"최근 6개월 실거래 ({rtms['count']}건)"
        kpi3_val = rtms.get("avg_price_text", "-")
        kpi3_sub = (
            f"평균 {rtms['avg_per_sqm_text']}"
            if rtms.get("avg_per_sqm_text") not in ("", "-", None)
            else rtms.get("scope_label", "인근 실거래 기준")
        )
    else:
        kpi3_lbl = "학군 / 초등학교 거리"
        kpi3_val = "초품아 도보권" if sc.get("chopuma") else (sc.get("nearest_elem") or "인근 학군 확인")
        kpi3_sub = (
            f"{sc.get('nearest_elem', '')} · 학원 {cnts.get('academy_500m', 0)}개"
            if sc.get("nearest_elem")
            else f"학원(500m) {cnts.get('academy_500m', 0)}개 · 어린이집 {cnts.get('daycare_500m', 0)}개"
        )

    # KPI 4: 행정동 인구 / 연령
    if pop.get("success") and pop.get("stats"):
        ps = pop["stats"]
        kpi4_val = f"{int(ps.get('총_인구수', 0)):,}명"
        dong_nm = (ctx["region"].get("dong") or "행정동")
        if age_pop.get("success") and age_pop.get("stats"):
            aps = age_pop["stats"]
            kpi4_sub = f"{dong_nm} · 20~30대 {aps.get('20_30대_비중', 0)}% · 40~50대 {aps.get('40_50대_비중', 0)}%"
        else:
            kpi4_sub = f"{dong_nm} · 세대당 {ps.get('세대당_인구', 0)}명"
    else:
        kpi4_val = infra.get("nearest_subway") or f"버스 {bus.get('count_300m', '-')}개소"
        kpi4_sub = "핵심 교통·생활권 입지"

    kpi_cards = [
        ("전용면적 / 층수", ctx["area_ex"], f"{ctx['floor_str']} · 공급/계약 {ctx['area_ct']}"),
        ("주차 / 건축 연식", pk_main, age_txt),
        (kpi3_lbl, kpi3_val, kpi3_sub),
        ("행정동 인구 / 연령", kpi4_val, kpi4_sub),
    ]

    for idx, (k_lbl, k_val, k_sub) in enumerate(kpi_cards):
        cx = MARGIN_X + idx * (card_w + card_gap)
        _draw_rounded_rect(draw, (cx, y, cx + card_w, y + card_h), radius=8, fill=COLOR_CARD_BG, outline=COLOR_BORDER)
        draw.text((cx + 16, y + 12), k_lbl, fill=COLOR_MUTED, font=f_kpi_lbl)
        kv_f = f_kpi_val
        if _text_width(draw, k_val, kv_f) > card_w - 30:
            kv_f = _load_font(20, bold=True)
        if _text_width(draw, k_val, kv_f) > card_w - 30:
            kv_f = _load_font(17, bold=True)
        draw.text((cx + 16, y + 39), _wrap_text(draw, k_val, kv_f, card_w - 30, max_lines=1)[0], fill=COLOR_NAVY, font=kv_f)
        for si, sl in enumerate(_wrap_text(draw, k_sub, f_kpi_sub, card_w - 30, max_lines=2)):
            draw.text((cx + 16, y + 75 + si * 20), sl, fill=COLOR_MUTED, font=f_kpi_sub)

    y += card_h + 18

    # 3. 좌/우 분할: 대표 사진 + 물건 기본 개요
    photo_img = _crop_cover_image(photo_bytes, 300, 226) if photo_bytes else None
    table_x = MARGIN_X + 324 if photo_img is not None else MARGIN_X
    table_w = content_w - 324 if photo_img is not None else content_w

    draw.text((table_x, y), "주거 매물 기본 개요", fill=COLOR_NAVY, font=f_sec)
    ty = y + 30
    draw.line((table_x, ty, table_x + table_w, ty), fill=COLOR_NAVY, width=2)

    scale_str = (
        f"총 {specs['총_세대_호수']:,}세대·호"
        + (f" / 승강기 {specs['승강기_총수']}대" if specs.get("승강기_총수") else "")
        if specs.get("총_세대_호수")
        else ctx["structure"]
    )
    overview_rows = [
        ("도로명 주소", ctx["road"]),
        ("유형 / 건축물 용도", f"{property_type} ({ctx['actual_use']})"),
        ("용도지역 / 관리비", f"{ctx['zoning']} / {ctx['maint_str']}"),
        ("전용 / 공급·계약", f"전용 {ctx['area_ex']} / 공급·계약 {ctx['area_ct']}"),
        ("해당층 / 주차 현황", f"{ctx['floor_str']} / {ctx['parking_str']}"),
        ("사용승인일 / 규모", f"{ctx['approval_date']} / {scale_str}"),
    ]
    lbl_col_w = 195
    cur_ty = ty
    for r_lbl, r_val in overview_rows:
        val_lines = _wrap_text(draw, r_val, f_td, table_w - lbl_col_w - 22, max_lines=2)
        rh = 38 if len(val_lines) == 1 else 56
        ry1, ry2 = cur_ty, cur_ty + rh
        draw.rectangle((table_x, ry1, table_x + lbl_col_w, ry2), fill=COLOR_CARD_BG)
        draw.rectangle((table_x + lbl_col_w, ry1, table_x + table_w, ry2), fill=COLOR_BG)
        draw.line((table_x, ry2, table_x + table_w, ry2), fill=COLOR_DIVIDER, width=1)
        draw.text((table_x + 12, ry1 + (rh - 20) // 2), r_lbl, fill=COLOR_TEXT, font=f_td_b)
        val_top = ry1 + 9 if len(val_lines) == 1 else ry1 + 7
        for vi, vl in enumerate(val_lines):
            draw.text((table_x + lbl_col_w + 12, val_top + vi * 21), vl, fill=COLOR_TEXT, font=f_td)
        cur_ty = ry2

    if photo_img is not None:
        photo_card_h = max(258, cur_ty - y)
        photo_fit = _crop_cover_image(photo_bytes, 300, photo_card_h - 34) if photo_bytes else photo_img
        _draw_rounded_rect(draw, (MARGIN_X, y, MARGIN_X + 306, y + photo_card_h), radius=8, fill=COLOR_CARD_BG, outline=COLOR_BORDER)
        if photo_fit is not None:
            canvas.paste(photo_fit, (MARGIN_X + 3, y + 3))
        cap = "매물 대표 외관/내부"
        cw = _text_width(draw, cap, f_kpi_sub)
        draw.text((MARGIN_X + (306 - cw) / 2, y + photo_card_h - 26), cap, fill=COLOR_MUTED, font=f_kpi_sub)

    y = max(y + 262 if photo_img is not None else cur_ty, cur_ty) + 18

    # 4. 실거래가 비교표 (또는 생활 인프라 핵심표) + [교통·학군] / [생활권·인구] 2단 배지 카드
    hdr_h = 36
    s_row_h = 34
    if rtms.get("success") and rtms.get("rows"):
        draw.text((MARGIN_X, y), f"국토부 최근 6개월 실거래 시세 ({rtms.get('scope_label', '')})", fill=COLOR_NAVY, font=f_sec)
        y += 30
        draw.rectangle((MARGIN_X, y, CANVAS_W - MARGIN_X, y + hdr_h), fill=COLOR_NAVY)
        cols = [("계약일", 16), ("단지 / 유형", 155), ("면적(㎡)", 515), ("층", 650), ("실거래가", 735), ("㎡당 단가", 955)]
        for c_lbl, off in cols:
            draw.text((MARGIN_X + off, y + 8), c_lbl, fill="#FFFFFF", font=f_th)
        y += hdr_h
        for idx_r, rr in enumerate((rtms.get("rows") or [])[:4]):
            ry1, ry2 = y, y + s_row_h
            bg = COLOR_BG if idx_r % 2 == 0 else COLOR_ROW_ALT
            draw.rectangle((MARGIN_X, ry1, CANVAS_W - MARGIN_X, ry2), fill=bg)
            draw.line((MARGIN_X, ry2, CANVAS_W - MARGIN_X, ry2), fill=COLOR_DIVIDER, width=1)
            draw.text((MARGIN_X + 16, ry1 + 7), str(rr["계약일"]), fill=COLOR_TEXT, font=f_td)
            draw.text((MARGIN_X + 155, ry1 + 7), _wrap_text(draw, str(rr["단지/유형"]), f_td_b, 345, 1)[0], fill=COLOR_NAVY, font=f_td_b)
            draw.text((MARGIN_X + 515, ry1 + 7), str(rr["면적(㎡)"]), fill=COLOR_TEXT, font=f_td)
            draw.text((MARGIN_X + 650, ry1 + 7), str(rr["층"]), fill=COLOR_TEXT, font=f_td)
            draw.text((MARGIN_X + 735, ry1 + 7), str(rr["실거래가"]), fill=COLOR_BLUE, font=f_td_b)
            draw.text((MARGIN_X + 955, ry1 + 7), str(rr["㎡당 단가"]), fill=COLOR_MUTED, font=f_td)
            y += s_row_h
        y += 10
    else:
        draw.text((MARGIN_X, y), "주거 입지 · 학군 · 생활 인프라 현황", fill=COLOR_NAVY, font=f_sec)
        y += 30
        infra_rows = (infra.get("infra_rows") or [])[:6]
        half_gap = 16
        half_w = (content_w - half_gap) // 2
        for b_idx in (0, 1):
            bx = MARGIN_X + b_idx * (half_w + half_gap)
            draw.rectangle((bx, y, bx + half_w, y + hdr_h), fill=COLOR_NAVY)
            draw.text((bx + 12, y + 8), "구분", fill="#FFFFFF", font=f_th)
            draw.text((bx + 195, y + 8), "개수", fill="#FFFFFF", font=f_th)
            draw.text((bx + 295, y + 8), "주요 시설", fill="#FFFFFF", font=f_th)
            for idx_i, ir in enumerate(infra_rows[b_idx * 3 : (b_idx + 1) * 3]):
                ry1 = y + hdr_h + idx_i * s_row_h
                ry2 = ry1 + s_row_h
                draw.rectangle((bx, ry1, bx + half_w, ry2), fill=COLOR_BG if idx_i % 2 == 0 else COLOR_ROW_ALT)
                draw.line((bx, ry2, bx + half_w, ry2), fill=COLOR_DIVIDER, width=1)
                lbl_clean = ir["생활 인프라"].replace("어린이집·유치원", "어린이집").replace("병원 / 약국", "병원·약국")
                cnt_clean = ir["개수"].replace("병원 ", "").replace("약국 ", "")
                main_clean = str(ir["주요 시설 (가까운 순)"]).split(",")[0].strip()
                draw.text((bx + 12, ry1 + 7), _wrap_text(draw, lbl_clean, f_td_b, 185, 1)[0], fill=COLOR_TEXT, font=f_td_b)
                draw.text((bx + 202, ry1 + 7), _wrap_text(draw, cnt_clean, f_td_b, 92, 1)[0], fill=COLOR_BLUE, font=f_td_b)
                draw.text((bx + 298, ry1 + 7), _wrap_text(draw, main_clean, f_kpi_sub, half_w - 308, 1)[0], fill=COLOR_TEXT, font=f_kpi_sub)
        y += hdr_h + s_row_h * 3 + 10

    # [교통·학군] / [생활권·인구] 멀티라인 배지 카드 (잘림 0%)
    t_parts: list[str] = []
    if infra.get("nearest_subway"):
        t_parts.append(f"지하철 {infra['nearest_subway']}")
    if bus.get("success"):
        t_parts.append(f"버스 300m {bus.get('count_300m', 0)}개 / 500m {bus.get('count_500m', 0)}개")
    if sc.get("nearest_elem"):
        t_parts.append(f"초등 {sc['nearest_elem']}" + (" [초품아]" if sc.get("chopuma") else ""))
    if sc.get("middle"):
        t_parts.append(f"중학교 {sc['middle'][0]}")
    if sc.get("high"):
        t_parts.append(f"고교 {sc['high'][0]}")

    l_parts: list[str] = []
    if cnts:
        l_parts.append(
            f"어린이집 {cnts.get('daycare_500m', 0)} · 학원(500m) {cnts.get('academy_500m', 0)} · "
            f"마트(1km) {cnts.get('mart_1km', 0)} · 병원 {cnts.get('hospital_500m', 0)} · 공원 {cnts.get('park_800m', 0)}"
        )
    if age_pop.get("success") and age_pop.get("summary"):
        l_parts.append(f"연령 비중: {age_pop['summary']}")

    bar_items = [
        ("교통·학군", " · ".join(t_parts) if t_parts else "교통·학군 정보 확인 중"),
        ("생활·연령", "  |  ".join(l_parts) if l_parts else "생활권 정보 확인 중"),
    ]
    f_tag = _load_font(15, bold=True)
    tag_w, tag_h = 88, 24
    val_x = MARGIN_X + 14 + tag_w + 12
    val_w = (CANVAS_W - MARGIN_X - 16) - val_x

    bar_blocks: list[tuple[str, list[str], int]] = []
    inner_h = 12
    for t_lbl, t_txt in bar_items:
        w_l = _wrap_text(draw, t_txt, f_kpi_sub, val_w, max_lines=2)
        bh = max(tag_h + 4, len(w_l) * 21 + 4)
        bar_blocks.append((t_lbl, w_l, bh))
        inner_h += bh + 6
    bar_h = inner_h + 4

    _draw_rounded_rect(draw, (MARGIN_X, y, CANVAS_W - MARGIN_X, y + bar_h), radius=8, fill=COLOR_CARD_BG, outline=COLOR_BORDER)
    fy = y + 10
    for bi, (t_lbl, w_l, bh) in enumerate(bar_blocks):
        _draw_rounded_rect(draw, (MARGIN_X + 14, fy, MARGIN_X + 14 + tag_w, fy + tag_h), radius=5, fill="#E6EEF8")
        tw = _text_width(draw, t_lbl, f_tag)
        draw.text((MARGIN_X + 14 + (tag_w - tw) / 2, fy + 3), t_lbl, fill=COLOR_NAVY, font=f_tag)
        for li, wl in enumerate(w_l):
            draw.text((val_x, fy + 2 + li * 21), wl, fill=COLOR_TEXT, font=f_kpi_sub)
        fy += bh + 6
        if bi < len(bar_blocks) - 1:
            draw.line((MARGIN_X + 14, fy - 4, CANVAS_W - MARGIN_X - 14, fy - 4), fill=COLOR_DIVIDER, width=1)
    y += bar_h + 18

    # 5. 추천 실거주·투자 타깃 TOP 3 및 추천 이유 (2단 배지 구조)
    draw.text((MARGIN_X, y), "데이터 기반 추천 실거주·투자 타깃 TOP 3 및 추천 이유", fill=COLOR_NAVY, font=f_sec)
    y += 30
    draw.rectangle((MARGIN_X, y, CANVAS_W - MARGIN_X, y + hdr_h), fill=COLOR_NAVY)
    draw.text((MARGIN_X + 16, y + 8), "순위", fill="#FFFFFF", font=f_th)
    draw.text((MARGIN_X + 95, y + 8), "추천 타깃", fill="#FFFFFF", font=f_th)
    draw.text((MARGIN_X + 375, y + 8), "핵심 생활 포인트 · 체크사항  /  하단: 추천 이유", fill="#FFFFFF", font=f_th)
    y += hdr_h

    f_rtag = _load_font(14, bold=True)
    f_meta = _load_font(15, bold=False)
    f_reason = _load_font(16, bold=False)
    r_tag_w, r_tag_h = 74, 22

    for idx, item in enumerate((report.get("추천_타깃_TOP3") or [])[:3]):
        rank_txt = f"TOP {item.get('순위', idx + 1)}"
        t_name = _sanitize_no_pyeong(item.get("추천_타깃", ""))
        pt = _to_nominal_summary(item.get("핵심_생활_포인트", ""), 42)
        ck = _to_nominal_summary(item.get("체크포인트", ""), 34)
        meta_txt = "  |  ".join([x for x in (pt, f"체크: {ck}" if ck else "") if x]) or "실거주·투자 적합"
        reason_txt = _sanitize_no_pyeong(item.get("추천_사유", "")).rstrip(" .·") or "입지·생활권 우수"

        name_l = _wrap_text(draw, t_name, f_td_b, 264, max_lines=2)
        meta_l = _wrap_text(draw, meta_txt, f_meta, content_w - 390, max_lines=2)
        top_h = max(len(name_l), len(meta_l), 1) * 20 + 6

        rx = MARGIN_X + 95 + r_tag_w + 10
        r_l = _wrap_text(draw, reason_txt, f_reason, (CANVAS_W - MARGIN_X - 16) - rx, max_lines=2)
        r_h = max(r_tag_h + 2, len(r_l) * 20 + 2)
        rh = 8 + top_h + 5 + r_h + 8

        draw.rectangle((MARGIN_X, y, CANVAS_W - MARGIN_X, y + rh), fill=COLOR_BG if idx % 2 == 0 else COLOR_ROW_ALT)
        draw.line((MARGIN_X, y + rh, CANVAS_W - MARGIN_X, y + rh), fill=COLOR_BORDER, width=1)

        ty0 = y + 8
        draw.text((MARGIN_X + 16, ty0), rank_txt, fill=COLOR_BLUE, font=f_td_b)
        for li, nl in enumerate(name_l):
            draw.text((MARGIN_X + 95, ty0 + li * 20), nl, fill=COLOR_NAVY, font=f_td_b)
        for li, ml in enumerate(meta_l):
            draw.text((MARGIN_X + 375, ty0 + 1 + li * 20), ml, fill=COLOR_MUTED, font=f_meta)

        sub_y = ty0 + top_h
        draw.line((MARGIN_X + 95, sub_y - 2, CANVAS_W - MARGIN_X - 16, sub_y - 2), fill=COLOR_DIVIDER, width=1)
        ry0 = sub_y + 3
        _draw_rounded_rect(draw, (MARGIN_X + 95, ry0, MARGIN_X + 95 + r_tag_w, ry0 + r_tag_h), radius=5, fill="#DBEAFE")
        rtw = _text_width(draw, "추천 이유", f_rtag)
        draw.text((MARGIN_X + 95 + (r_tag_w - rtw) / 2, ry0 + 3), "추천 이유", fill=COLOR_NAVY, font=f_rtag)
        for li, rl in enumerate(r_l):
            draw.text((rx, ry0 + 1 + li * 20), rl, fill=COLOR_TEXT, font=f_reason)
        y += rh

    y += 16

    # 6. 하단 핵심 입지 및 시세 분석 요약 박스 (A4 끝선까지 균형 배치)
    footer_y = CANVAS_H - 60
    max_box_bottom = footer_y - 18
    available_box_h = max(165, max_box_bottom - y)

    summary_rows: list[tuple[str, str]] = []
    default_labels = ["교통·학군", "생활권·인구", "시세·가치", "추천 전략", "계약 전 체크"]
    for idx_b, raw_b in enumerate((report.get("제안서용_핵심요약_5줄") or [])[:5]):
        cl = _sanitize_no_pyeong(str(raw_b)).lstrip("•-▪ ").strip()
        if ":" in cl and cl.index(":") <= 14:
            lb, bd = cl.split(":", 1)
            summary_rows.append((lb.strip(), _to_nominal_summary(bd.strip(), 110)))
        elif cl:
            summary_rows.append((default_labels[idx_b] if idx_b < 5 else "핵심 포인트", _to_nominal_summary(cl, 110)))
    if not summary_rows:
        for idx_d, dline in enumerate((report.get("입지_생활권_진단_3줄") or [])[:3]):
            summary_rows.append((default_labels[idx_d], _to_nominal_summary(dline, 110)))

    f_pill = _load_font(15, bold=True)
    pill_w, pill_h = 124, 28
    text_x = MARGIN_X + 24 + pill_w + 16
    max_text_w = (CANVAS_W - MARGIN_X - 22) - text_x
    header_pad, bottom_pad = 54, 14

    rendered_rows: list[tuple[str, list[str], int]] = []
    chosen_font = _load_font(17, bold=False)
    chosen_lh = 24
    for fsz, lh, lcap, mgap in ((17, 24, 2, 10), (16, 22, 2, 8), (16, 22, 1, 6)):
        cf = _load_font(fsz, bold=False)
        tmp: list[tuple[str, list[str], int]] = []
        th_sum = header_pad + bottom_pad
        fits = True
        for r_lbl, r_body in summary_rows:
            wl = _wrap_text(draw, r_body, cf, max_text_w, max_lines=lcap)
            bh = max(pill_h + 4, len(wl) * lh + 4)
            if th_sum + bh + mgap > available_box_h:
                fits = False
                break
            tmp.append((r_lbl, wl, bh))
            th_sum += bh + mgap
        if fits or (fsz == 16 and lcap == 1):
            rendered_rows, chosen_font, chosen_lh = tmp, cf, lh
            break

    box_h = available_box_h
    tot_ch = sum(r[2] for r in rendered_rows)
    rcnt = len(rendered_rows)
    row_gap = min(24, max(6, max(0, (box_h - header_pad - bottom_pad) - tot_ch) // (rcnt - 1))) if rcnt > 1 else 10

    _draw_rounded_rect(draw, (MARGIN_X, y, CANVAS_W - MARGIN_X, y + box_h), radius=10, fill=COLOR_CARD_BG, outline=COLOR_BORDER)
    draw.rounded_rectangle((MARGIN_X, y, MARGIN_X + 8, y + box_h), radius=4, fill=COLOR_NAVY)
    draw.text((MARGIN_X + 24, y + 15), "핵심 주거 입지 및 시세 분석 요약", fill=COLOR_NAVY, font=f_sec)

    used_h = tot_ch + row_gap * max(0, rcnt - 1)
    by = y + header_pad + min(max(0, ((box_h - header_pad - bottom_pad) - used_h) // 2), 12)
    for idx_r, (r_lbl, wl, bh) in enumerate(rendered_rows):
        px = MARGIN_X + 24
        p_bg = "#FEE2E2" if "체크" in r_lbl else "#E6EEF8"
        p_fg = "#991B1B" if "체크" in r_lbl else COLOR_NAVY
        _draw_rounded_rect(draw, (px, by, px + pill_w, by + pill_h), radius=6, fill=p_bg)
        lw = _text_width(draw, r_lbl, f_pill)
        draw.text((px + (pill_w - lw) / 2, by + 5), r_lbl, fill=p_fg, font=f_pill)
        for wi, line_s in enumerate(wl):
            draw.text((text_x, by + 3 + wi * chosen_lh), line_s, fill=COLOR_TEXT, font=chosen_font)
        by += bh + row_gap
        if idx_r < rcnt - 1:
            div_y = by - row_gap // 2 - 2
            draw.line((MARGIN_X + 24, div_y, CANVAS_W - MARGIN_X - 22, div_y), fill=COLOR_DIVIDER, width=1)

    # 7. 푸터
    draw.line((MARGIN_X, footer_y - 12, CANVAS_W - MARGIN_X, footer_y - 12), fill=COLOR_DIVIDER, width=1)
    draw.text(
        (MARGIN_X, footer_y),
        "※ 건축물대장 세부 용도·권리관계·실거래 시세는 계약 전 등기부·대장 최종 확인 필요",
        fill=COLOR_MUTED,
        font=f_footer,
    )
    date_str = f"작성일: {datetime.now().strftime('%Y. %m. %d.')}"
    dw = _text_width(draw, date_str, f_footer)
    draw.text((CANVAS_W - MARGIN_X - dw, footer_y), date_str, fill=COLOR_MUTED, font=f_footer)

    jpg_buf = io.BytesIO()
    canvas.save(jpg_buf, format="JPEG", quality=94, subsampling=0)
    pdf_buf = io.BytesIO()
    canvas.save(pdf_buf, format="PDF", resolution=150.0)
    return jpg_buf.getvalue(), pdf_buf.getvalue()
