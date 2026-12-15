from __future__ import annotations

import html
import json
import re
from typing import Any, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEMINI_MODEL_NAME = "gemini-3.5-flash"
GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-flash-latest")

# 비법정 단위 '평' 탐지 패턴 (평균/평가/평일 등 일반 한글 단어는 제외)
PYEONG_UNIT_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?\s*평(?:대|형|수|당|짜리)?|\b평당\b|\b평수\b|\(\s*약?\s*\d+(?:\.\d+)?\s*평\s*\))"
)


# -----------------------------------------------------------------------------
# 1. 3단계 AI 종합 분석 Pydantic 스키마
# -----------------------------------------------------------------------------
class RecommendedBusiness(BaseModel):
    순위: int = Field(description="추천 순위 (1, 2, 3)")
    업종명: str = Field(description="구체적인 추천 업종명 (예: 프리미엄 오뎅바·요리주점)")
    추천_사유: str = Field(
        description="상권 데이터(집객시설, 300m/500m/1000m 업종 분포, 동선 시너지)에 근거한 논리적 추천 사유"
    )
    인허가_적합성: str = Field(
        description="건축물대장 실제 용도 및 토지이용계획(용도지역·지구단위·상대보호구역 등) 기준 인허가 가능 여부 및 유의사항"
    )
    수익성_및_면적_적합성: str = Field(
        description="전용면적(㎡)과 보증금·월세·관리비 수준 대비 객단가·회전율·손익분기(BEP) 적합성 분석 (평 단위 절대 사용 금지)"
    )
    필수_시설_체크포인트: str = Field(
        description="주방 덕트/배기, 급배수, 전기 증설, 정화조 용량, 주차·간판 등 창업 전 필수 확인 설비 항목"
    )


class CommercialReportResult(BaseModel):
    핵심_상권_유형: str = Field(
        description="해당 입지의 상권 성격을 한 줄로 규정 (예: 역세권 오피스·학원 복합 배후 상권)"
    )
    입지_상권_진단_3줄: list[str] = Field(
        min_length=3,
        max_length=3,
        description="집객시설 및 반경 300m/500m/1,000m 업종 분포 데이터에 기반한 핵심 3줄 요약",
    )
    수요_공급_갭_분석: str = Field(
        description="반경별 업종 점포 수와 집객시설 데이터를 교차 분석한 수요 대비 공급 과잉·공백(Gap) 진단"
    )
    업종_동선_시너지_분석: str = Field(
        description="1차·2차 소비 동선 및 주간·야간 시간대 연계 시너지 분석 (예: 1차 식사 밀집 상권 내 2차 주점/오뎅바/카페 보완 전략)"
    )
    추천_업종_TOP3: list[RecommendedBusiness] = Field(
        min_length=3,
        max_length=3,
        description="법적(건축물용도·토지이용계획)·물리적(전용면적 ㎡·층수·시설)·경제적(임대료) 필터링을 통과한 추천 업종 TOP 3",
    )
    리스크_체크사항: list[str] = Field(
        default_factory=list,
        description="서류 불일치 경고, 학교정화구역(상대보호구역), 층수/주차 등 계약 전 반드시 확인할 실무 리스크 목록",
    )
    신소장_총평: str = Field(
        description="부산 사상구 참좋은공인중개사사무소 황금터잡이 신소장의 팩트 중심 비즈니스 파트너 어조 총평 (2~3문장)"
    )
    당근용_제목_한줄: str = Field(
        default="",
        description="당근마켓 부동산 게시글 첫 줄용 핵심 제목 (35자 이내, 과장 금지·위치/핵심강점 중심, 평 단위 금지)",
    )
    당근용_추천업종_한줄요약: list[str] = Field(
        default_factory=list,
        description="추천 업종 TOP 3를 당근마켓용으로 각 40자 이내 1줄로 압축한 목록 3개 (예: '요리주점·이자카야: 1차 식사 후 2차 수요 흡수에 최적')",
    )


# -----------------------------------------------------------------------------
# 2. 비법정 단위('평') 방지 및 텍스트 유틸리티
# -----------------------------------------------------------------------------
def _sanitize_no_pyeong(text: str) -> str:
    """출력 텍스트에 비법정 단위('평')가 실수로 포함된 경우 법정 단위(㎡) 표현으로 정리합니다."""
    if not text:
        return ""
    cleaned = re.sub(r"\(\s*약?\s*\d+(?:\.\d+)?\s*평(?:대|형)?\s*\)", "", text)
    cleaned = re.sub(r"평당", "㎡당", cleaned)
    cleaned = re.sub(r"평수", "면적(㎡)", cleaned)

    def _replace_num_pyeong(match: re.Match[str]) -> str:
        num = float(match.group(1))
        sqm = num * 3.305785
        return f"약 {sqm:.1f}㎡"

    cleaned = re.sub(
        r"(\d+(?:\.\d+)?)\s*평(?:대|형|수|짜리)?",
        _replace_num_pyeong,
        cleaned,
    )
    cleaned = re.sub(r"  +", " ", cleaned)
    return cleaned.strip()


def sanitize_report_dict(report: dict[str, Any]) -> dict[str, Any]:
    """리포트 딕셔너리 전체 문자열에서 비법정 단위('평')를 제거/정규화합니다."""
    sanitized = dict(report)
    sanitized["핵심_상권_유형"] = _sanitize_no_pyeong(sanitized.get("핵심_상권_유형", ""))
    sanitized["입지_상권_진단_3줄"] = [
        _sanitize_no_pyeong(line) for line in sanitized.get("입지_상권_진단_3줄", [])
    ]
    sanitized["수요_공급_갭_분석"] = _sanitize_no_pyeong(sanitized.get("수요_공급_갭_분석", ""))
    sanitized["업종_동선_시너지_분석"] = _sanitize_no_pyeong(
        sanitized.get("업종_동선_시너지_분석", "")
    )
    sanitized["리스크_체크사항"] = [
        _sanitize_no_pyeong(item) for item in sanitized.get("리스크_체크사항", [])
    ]
    sanitized["신소장_총평"] = _sanitize_no_pyeong(sanitized.get("신소장_총평", ""))
    sanitized["당근용_제목_한줄"] = _sanitize_no_pyeong(
        sanitized.get("당근용_제목_한줄", "")
    )
    sanitized["당근용_추천업종_한줄요약"] = [
        _sanitize_no_pyeong(item)
        for item in sanitized.get("당근용_추천업종_한줄요약", [])
    ]

    cleaned_top3 = []
    for idx, biz in enumerate(sanitized.get("추천_업종_TOP3", []), start=1):
        cleaned_top3.append(
            {
                "순위": int(biz.get("순위", idx)),
                "업종명": _sanitize_no_pyeong(biz.get("업종명", "")),
                "추천_사유": _sanitize_no_pyeong(biz.get("추천_사유", "")),
                "인허가_적합성": _sanitize_no_pyeong(biz.get("인허가_적합성", "")),
                "수익성_및_면적_적합성": _sanitize_no_pyeong(
                    biz.get("수익성_및_면적_적합성", "")
                ),
                "필수_시설_체크포인트": _sanitize_no_pyeong(
                    biz.get("필수_시설_체크포인트", "")
                ),
            }
        )
    sanitized["추천_업종_TOP3"] = cleaned_top3
    return sanitized


def apply_word_joiner(text: str) -> str:
    """네이버 블로그 모바일/PC 줄바꿈 깨짐 방지를 위해 단어 내부 문자 사이에 \\u2060을 삽입합니다."""
    if not text:
        return ""
    lines = []
    for line in str(text).splitlines():
        tokens = line.split(" ")
        joined_tokens = [
            "\u2060".join(list(token)) if len(token) > 1 else token for token in tokens
        ]
        lines.append(" ".join(joined_tokens))
    return "\n".join(lines)


def _wj_html(text: str) -> str:
    """\\u2060 줄바꿈 방지 문자를 적용한 뒤 HTML 이스케이프하고 줄바꿈을 <br>로 변환합니다."""
    return html.escape(apply_word_joiner(text)).replace("\n", "<br>")


# -----------------------------------------------------------------------------
# 3. Gemini 3단계 종합 분석 리포트 생성
# -----------------------------------------------------------------------------
def generate_stage3_ai_report(
    api_key: str,
    parsed_result: dict[str, Any],
    cross_check_warnings: list[dict[str, str]],
    stage2_result: Optional[dict[str, Any]],
    field_memo: str = "",
) -> dict[str, Any]:
    """1단계 서류 + 2단계 API + 현장 메모를 종합해 '황금터잡이 신소장' AI 상권분석 리포트를 생성합니다."""
    client = genai.Client(api_key=api_key)

    html_info = parsed_result.get("html_info", {})
    ledger = parsed_result.get("building_ledger", {})
    land_pdf = parsed_result.get("land_use_plan")
    land_auto = (stage2_result or {}).get("land_use_auto") or {}
    effective_land = land_pdf if land_pdf else land_auto.get("land_use_plan")

    facilities_rows = ((stage2_result or {}).get("facilities") or {}).get("rows") or []
    schools_200m = ((stage2_result or {}).get("facilities") or {}).get("schools_within_200m") or []
    stores_info = (stage2_result or {}).get("commercial_stores") or {}
    store_rows = stores_info.get("rows") or []
    geocode = (stage2_result or {}).get("geocode") or {}
    backdrop = (stage2_result or {}).get("precision_backdrop") or {}
    res_500 = backdrop.get("residential_500m") or {}
    bus_info = backdrop.get("bus_stops") or {}
    pop_info = backdrop.get("population") or {}

    context_payload = {
        "중개대상물정보_HTML": html_info,
        "건축물대장_실제정보": ledger,
        "토지이용계획_정보": effective_land or "미확인",
        "토지이용계획_출처": (
            "토지이용계획확인서 PDF"
            if land_pdf
            else (land_auto.get("source_label") or "조회 실패")
        ),
        "서류_교차검증_불일치경고": cross_check_warnings,
        "좌표_및_매칭주소": {
            "매칭주소": geocode.get("matched_address", ""),
            "위도": geocode.get("y"),
            "경도": geocode.get("x"),
        },
        "반경_300m_500m_핵심_집객시설": facilities_rows,
        "반경_200m_이내_학교_감지": schools_200m,
        "반경_500m_아파트_주거_배후세대수": {
            "탐색된_단지수": res_500.get("complex_count", 0),
            "건축물대장_실측_단지수": res_500.get("verified_complex_count", 0),
            "공동주택_세대수_합계": res_500.get("total_households", 0),
            "오피스텔_호수_합계": res_500.get("total_officetel_units", 0),
            "총_배후_주거세대_호수": res_500.get("total_residential_units", 0),
            "주요_배후단지": (res_500.get("rows") or [])[:8],
        },
        "반경_300m_500m_버스정류장": {
            "조회성공여부": bus_info.get("success", False),
            "반경_300m_정류장수": bus_info.get("count_300m"),
            "반경_500m_정류장수": bus_info.get("count_500m"),
            "주요_정류장_및_교통거점": bus_info.get("major_names") or [],
        },
        "행정동_인구통계": pop_info.get("stats") or {
            "행정동명": pop_info.get("h_name", ""),
            "상태": "미연동(배후 주거 세대수 및 집객시설 데이터 기준으로 진단)",
        },
        "반경_300m_500m_1000m_업종별_점포수": {
            "데이터출처": stores_info.get("source_label", ""),
            "비교표": store_rows,
        },
        "현장메모_및_점주인터뷰": field_memo.strip() if field_memo.strip() else "입력 없음",
    }

    system_instruction = (
        "당신은 부산 사상구 '참좋은공인중개사사무소'의 상가 전문 공인중개사 '황금터잡이 신소장'입니다.\n"
        "[필수 작성 원칙]\n"
        "1. 어조: 과장·감정적 수식어('대박', '무조건', '최고의 기회' 등)를 철저히 배제하고, "
        "오직 제공된 서류 팩트와 상권 수치 데이터에 근거한 논리적이고 신뢰감 있는 비즈니스 파트너 어조(~입니다/~됩니다/~권장합니다)로 작성하세요.\n"
        "2. 면적 단위 엄수: 비법정 단위인 '평'(예: 15평, 20평대, 평당, 평수)을 단 한 번도 사용하지 마세요. 모든 면적은 반드시 제곱미터(㎡)로만 표기하세요.\n"
        "3. 법적·물리적 필터링: 건축물대장의 실제 건축물용도(제1종/제2종근린생활시설, 판매시설 등), 토지이용계획(용도지역, 지구단위계획구역, 상대보호구역/학교정화구역 등), "
        "해당 층수 및 전용면적(㎡), 보증금·월세·관리비 부담 수준을 반드시 반영하여 실제로 인허가와 수익성이 성립하는 추천 업종 TOP 3만 선별하세요.\n"
        "4. 정밀 데이터 인용: 입지 진단 3줄 요약과 수요-공급 갭(Gap)·1·2차 동선 시너지 분석에는 반경 300m/500m/1,000m 실제 점포 수, 집객시설 수치와 함께 "
        "반경 500m 아파트·오피스텔 실측 배후 세대수, 버스정류장/교통 접근성, 행정동 인구통계(존재 시)를 구체적으로 인용해 설득력을 높이세요.\n"
        "5. 서류 불일치 경고가 있거나 반경 200m 이내 학교가 감지된 경우, 리스크_체크사항과 인허가_적합성에 명확히 반영하세요."
    )

    prompt = (
        "아래 수집된 상가 매물 서류 데이터, 2단계 외부 API 상권 데이터, 현장 메모를 종합하여 "
        "지정된 JSON 스키마에 따라 최종 상권·업종 통합 분석 리포트를 작성해 주세요.\n\n"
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
                    response_schema=CommercialReportResult,
                ),
            )
            break
        except Exception as exc:
            last_error = exc
            if "404" in str(exc) or "NOT_FOUND" in str(exc) or "503" in str(exc):
                continue
            raise

    if response is None:
        raise last_error or RuntimeError("Gemini API 호출에 실패했습니다.")

    parsed: Optional[CommercialReportResult] = None
    if getattr(response, "parsed", None) is not None:
        if isinstance(response.parsed, CommercialReportResult):
            parsed = response.parsed
        else:
            parsed = CommercialReportResult.model_validate(response.parsed)

    if parsed is None:
        if not response.text:
            raise ValueError("Gemini API로부터 유효한 3단계 리포트 JSON 응답을 받지 못했습니다.")
        parsed = CommercialReportResult.model_validate_json(response.text)

    return sanitize_report_dict(parsed.model_dump())


# -----------------------------------------------------------------------------
# 4. 출력물 A: 네이버 블로그 붙여넣기용 HTML 생성기
# -----------------------------------------------------------------------------
def build_naver_blog_html(
    parsed_result: dict[str, Any],
    cross_check_warnings: list[dict[str, str]],
    stage2_result: Optional[dict[str, Any]],
    report: dict[str, Any],
) -> str:
    """네이버 블로그(스마트에디터 ONE) 붙여넣기용 [상가 상권 및 추천 업종 TOP 3 분석표] HTML을 생성합니다."""
    html_info = parsed_result.get("html_info", {})
    ledger = parsed_result.get("building_ledger", {})
    land_pdf = parsed_result.get("land_use_plan")
    land_auto = (stage2_result or {}).get("land_use_auto") or {}
    effective_land = land_pdf if land_pdf else (land_auto.get("land_use_plan") or {})

    facilities_rows = ((stage2_result or {}).get("facilities") or {}).get("rows") or []
    stores_info = (stage2_result or {}).get("commercial_stores") or {}
    store_rows = stores_info.get("rows") or []

    location_display = _sanitize_no_pyeong(
        ledger.get("도로명주소")
        if ledger.get("도로명주소") not in ("", "미기재", None)
        else (ledger.get("지번주소") or html_info.get("소재지", "미기재"))
    )
    area_display = _sanitize_no_pyeong(html_info.get("전용면적", "미기재"))
    floor_display = _sanitize_no_pyeong(html_info.get("해당층_총층", "미기재"))
    rent_display = _sanitize_no_pyeong(
        f"보증금 {html_info.get('보증금', '미기재')} / 월세 {html_info.get('월세', '미기재')} / 관리비 {html_info.get('관리비', '미기재')}"
    )
    use_display = _sanitize_no_pyeong(
        ledger.get("실제_건축물용도") or html_info.get("표기된_건축물용도", "미기재")
    )
    zoning_display = _sanitize_no_pyeong(effective_land.get("용도지역", "확인 필요"))

    # 1) 입지 및 상권 진단 3줄 요약 HTML
    summary_items_html = []
    for idx, line in enumerate(report.get("입지_상권_진단_3줄", []), start=1):
        summary_items_html.append(
            f'<div style="margin:0 0 6px 0; line-height:1.65; color:#1E2229; font-size:14px;">'
            f'<span style="color:#B7791F; font-weight:700;">{idx}.</span> {_wj_html(line)}'
            f"</div>"
        )
    summary_block_html = "".join(summary_items_html)

    # 2) 핵심 집객시설 요약 한 줄
    fac_badges = []
    for row in facilities_rows:
        name_part = str(row.get("집객시설", "")).split("(")[0].strip()
        fac_badges.append(
            f"{name_part} 300m {row.get('반경 300m', 0)}개 / 500m {row.get('반경 500m', 0)}개"
        )
    fac_summary_text = " · ".join(fac_badges) if fac_badges else "조회 데이터 없음"

    # 3) 반경별 업종 분포 표 행 생성
    store_rows_html = []
    for idx, row in enumerate(store_rows):
        row_bg = "#FFFFFF" if idx % 2 == 0 else "#FAF8F3"
        store_rows_html.append(
            f'<tr style="background-color:{row_bg};">'
            f'<td style="padding:7px 10px; border:1px solid #D8DCE3; font-size:13px; font-weight:600; color:#1E2229; text-align:left;">{_wj_html(str(row.get("업종", "")))}</td>'
            f'<td style="padding:7px 10px; border:1px solid #D8DCE3; font-size:13px; color:#1E2229; text-align:center;">{_wj_html(f"{int(row.get("반경 300m", 0)):,}개")}</td>'
            f'<td style="padding:7px 10px; border:1px solid #D8DCE3; font-size:13px; color:#1E2229; text-align:center;">{_wj_html(f"{int(row.get("반경 500m", 0)):,}개")}</td>'
            f'<td style="padding:7px 10px; border:1px solid #D8DCE3; font-size:13px; color:#1E2229; text-align:center;">{_wj_html(f"{int(row.get("반경 1,000m", 0)):,}개")}</td>'
            f"</tr>"
        )
    store_table_html = (
        '<table style="width:100%; border-collapse:collapse; margin-top:6px;">'
        "<thead>"
        '<tr style="background-color:#181C24;">'
        f'<th style="padding:8px 10px; border:1px solid #1E2229; color:#DAA844; font-size:13px; font-weight:700; text-align:left;">{_wj_html("업종 구분")}</th>'
        f'<th style="padding:8px 10px; border:1px solid #1E2229; color:#FFFFFF; font-size:13px; font-weight:700; text-align:center;">{_wj_html("반경 300m")}</th>'
        f'<th style="padding:8px 10px; border:1px solid #1E2229; color:#FFFFFF; font-size:13px; font-weight:700; text-align:center;">{_wj_html("반경 500m")}</th>'
        f'<th style="padding:8px 10px; border:1px solid #1E2229; color:#FFFFFF; font-size:13px; font-weight:700; text-align:center;">{_wj_html("반경 1,000m")}</th>'
        "</tr>"
        "</thead>"
        f"<tbody>{''.join(store_rows_html)}</tbody>"
        "</table>"
        if store_rows_html
        else f'<div style="font-size:13px; color:#555;">{_wj_html("업종 분포 데이터 없음")}</div>'
    )

    # 4) 추천 업종 TOP 3 행 생성
    top3_rows_html = []
    for biz in report.get("추천_업종_TOP3", []):
        rank = biz.get("순위", "")
        rank_label = f"TOP {rank}"
        top3_rows_html.append(
            "<tr>"
            '<td style="width:18%; padding:12px 10px; border:1px solid #D8DCE3; background-color:#FAF8F3; vertical-align:top; text-align:center;">'
            f'<div style="display:inline-block; padding:3px 9px; background-color:#181C24; color:#DAA844; font-size:12px; font-weight:700; border-radius:4px; margin-bottom:6px;">{_wj_html(rank_label)}</div>'
            f'<div style="font-size:14px; font-weight:700; color:#1E2229; line-height:1.45;">{_wj_html(biz.get("업종명", ""))}</div>'
            "</td>"
            '<td style="width:82%; padding:12px 14px; border:1px solid #D8DCE3; background-color:#FFFFFF; vertical-align:top; font-size:13.5px; line-height:1.65; color:#1E2229;">'
            f'<div style="margin-bottom:5px;"><span style="color:#B7791F; font-weight:700;">{_wj_html("▪ 추천 사유:")}</span> {_wj_html(biz.get("추천_사유", ""))}</div>'
            f'<div style="margin-bottom:5px;"><span style="color:#B7791F; font-weight:700;">{_wj_html("▪ 인허가 적합성:")}</span> {_wj_html(biz.get("인허가_적합성", ""))}</div>'
            f'<div style="margin-bottom:5px;"><span style="color:#B7791F; font-weight:700;">{_wj_html("▪ 면적(㎡)·수익성:")}</span> {_wj_html(biz.get("수익성_및_면적_적합성", ""))}</div>'
            f'<div><span style="color:#B7791F; font-weight:700;">{_wj_html("▪ 필수 시설 체크:")}</span> {_wj_html(biz.get("필수_시설_체크포인트", ""))}</div>'
            "</td>"
            "</tr>"
        )

    # 5) 실무 리스크 체크사항 (서류 불일치 + AI 도출 리스크)
    risk_items: list[str] = []
    for warn in cross_check_warnings:
        risk_items.append(
            f"[서류 불일치] {warn.get('항목', '')}: HTML({warn.get('HTML 표기', '')}) ↔ 건축물대장({warn.get('건축물대장 실제', '')})"
        )
    for r in report.get("리스크_체크사항", []):
        if r and r not in risk_items:
            risk_items.append(r)

    risk_row_html = ""
    if risk_items:
        risk_lines = "".join(
            f'<div style="margin:0 0 4px 0; font-size:13px; color:#7F1D1D; line-height:1.6;">• {_wj_html(item)}</div>'
            for item in risk_items
        )
        risk_row_html = (
            "<tr>"
            f'<th style="width:22%; padding:11px 12px; border:1px solid #D8DCE3; background-color:#FEF2F2; color:#991B1B; font-size:13.5px; font-weight:700; text-align:left; vertical-align:top;">{_wj_html("계약 전 체크포인트")}</th>'
            f'<td style="width:78%; padding:11px 14px; border:1px solid #D8DCE3; background-color:#FFFDFD; vertical-align:top;">{risk_lines}</td>'
            "</tr>"
        )

    data_source_note = stores_info.get("source_label") or "상권 API 집계"

    # 4단계 정밀 배후·교통·인구 요약 줄 생성
    backdrop = (stage2_result or {}).get("precision_backdrop") or {}
    res_500 = backdrop.get("residential_500m") or {}
    bus_info = backdrop.get("bus_stops") or {}
    pop_info = backdrop.get("population") or {}
    backdrop_parts: list[str] = []

    if res_500.get("complex_count", 0) > 0:
        hhld_sum = int(res_500.get("total_households", 0))
        off_sum = int(res_500.get("total_officetel_units", 0))
        tot_units = int(res_500.get("total_residential_units", 0))
        if tot_units > 0:
            backdrop_parts.append(
                f"반경 500m 주거배후 {res_500['complex_count']}개 단지 (확인 {tot_units:,}세대·호: 공동주택 {hhld_sum:,}세대 + 오피스텔·호수 {off_sum:,}호)"
            )
        else:
            backdrop_parts.append(f"반경 500m 아파트·오피스텔 {res_500['complex_count']}개 단지 확인")

    if bus_info.get("success"):
        backdrop_parts.append(
            f"버스정류장 300m {bus_info.get('count_300m', 0)}개소 / 500m {bus_info.get('count_500m', 0)}개소"
        )
    elif bus_info.get("major_names"):
        backdrop_parts.append(f"인근 대중교통 거점: {', '.join(bus_info['major_names'][:2])}")

    if pop_info.get("success") and pop_info.get("stats"):
        ps = pop_info["stats"]
        backdrop_parts.append(
            f"{ps.get('행정동명', '행정동')} 인구 {int(ps.get('총_인구수', 0)):,}명 / {int(ps.get('총_세대수', 0)):,}세대 ({ps.get('기준년월', '')})"
        )

    backdrop_box_html = (
        f'<div style="margin-top:6px; padding:8px 10px; background-color:#FAF8F3; border-left:3px solid #B7791F; font-size:12.5px; color:#1E2229; line-height:1.55;">'
        f'<span style="color:#B7791F; font-weight:700;">{_wj_html("배후 주거·교통·인구:")}</span> {_wj_html(" · ".join(backdrop_parts))}'
        f"</div>"
        if backdrop_parts
        else ""
    )

    full_html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>상가 상권 및 추천 업종 TOP 3 분석표</title>
</head>
<body style="margin:0; padding:16px; background-color:#F4F5F7; font-family:'Malgun Gothic','Apple SD Gothic Neo','Noto Sans KR',sans-serif;">
  <div style="max-width:780px; margin:0 auto 14px auto; text-align:center;">
    <button id="copy-report-btn" type="button" onclick="copyReportTable()" style="width:100%; padding:13px 18px; background-color:#2563EB; color:#FFFFFF; border:none; border-radius:8px; font-size:15px; font-weight:700; cursor:pointer; box-shadow:0 2px 6px rgba(37,99,235,0.28); transition:background-color 0.2s;">
      📋 이 상권분석표 전체 복사하기 (클릭 후 블로그에 Ctrl+V)
    </button>
  </div>

  <div id="copy-target" style="max-width:780px; margin:0 auto; background-color:#FFFFFF; border:2px solid #1E2229; font-family:'Malgun Gothic','Apple SD Gothic Neo','Noto Sans KR',sans-serif; color:#1E2229;">
    <!-- 헤더 -->
    <table style="width:100%; border-collapse:collapse;">
      <tr>
        <td style="background-color:#181C24; padding:18px 20px; border-bottom:3px solid #DAA844;">
          <div style="font-size:12px; font-weight:700; color:#DAA844; letter-spacing:0.4px; margin-bottom:4px;">
            {_wj_html("부산 사상구 참좋은공인중개사사무소 · 황금터잡이 신소장")}
          </div>
          <div style="font-size:20px; font-weight:800; color:#FFFFFF; line-height:1.35;">
            {_wj_html("상가 상권 및 추천 업종 TOP 3 분석표")}
          </div>
          <div style="font-size:13px; color:#E5E7EB; margin-top:6px;">
            {_wj_html(f"핵심 상권 유형: {report.get('핵심_상권_유형', '')}")}
          </div>
        </td>
      </tr>
    </table>

    <!-- 매물 기본 요약 & 상권 진단 -->
    <table style="width:100%; border-collapse:collapse;">
      <tr>
        <th style="width:22%; padding:10px 12px; border:1px solid #D8DCE3; background-color:#FAF8F3; color:#B7791F; font-size:13.5px; font-weight:700; text-align:left; vertical-align:top;">
          {_wj_html("분석 대상 매물")}
        </th>
        <td style="width:78%; padding:10px 14px; border:1px solid #D8DCE3; background-color:#FFFFFF; font-size:13.5px; line-height:1.65; color:#1E2229;">
          <div><span style="color:#B7791F; font-weight:700;">{_wj_html("소재지:")}</span> {_wj_html(location_display)}</div>
          <div><span style="color:#B7791F; font-weight:700;">{_wj_html("면적/층수:")}</span> {_wj_html(f"전용 {area_display} ({floor_display})")} &nbsp;|&nbsp; <span style="color:#B7791F; font-weight:700;">{_wj_html("용도지역:")}</span> {_wj_html(zoning_display)}</div>
          <div><span style="color:#B7791F; font-weight:700;">{_wj_html("임대조건:")}</span> {_wj_html(rent_display)}</div>
          <div><span style="color:#B7791F; font-weight:700;">{_wj_html("실제 용도:")}</span> {_wj_html(use_display)}</div>
        </td>
      </tr>
      <tr>
        <th style="width:22%; padding:11px 12px; border:1px solid #D8DCE3; background-color:#FAF8F3; color:#B7791F; font-size:13.5px; font-weight:700; text-align:left; vertical-align:top;">
          {_wj_html("① 입지·상권 진단 (3줄 요약)")}
        </th>
        <td style="width:78%; padding:11px 14px; border:1px solid #D8DCE3; background-color:#FFFFFF; vertical-align:top;">
          {summary_block_html}
          <div style="margin-top:8px; padding:8px 10px; background-color:#F8F9FA; border-left:3px solid #DAA844; font-size:12.5px; color:#374151; line-height:1.55;">
            <span style="color:#B7791F; font-weight:700;">{_wj_html("핵심 집객시설:")}</span> {_wj_html(fac_summary_text)}
          </div>
          {backdrop_box_html}
        </td>
      </tr>
      <tr>
        <th style="width:22%; padding:11px 12px; border:1px solid #D8DCE3; background-color:#FAF8F3; color:#B7791F; font-size:13.5px; font-weight:700; text-align:left; vertical-align:top;">
          {_wj_html("② 반경별 업종 분포")}
        </th>
        <td style="width:78%; padding:11px 14px; border:1px solid #D8DCE3; background-color:#FFFFFF; vertical-align:top;">
          {store_table_html}
          <div style="margin-top:6px; font-size:11.5px; color:#6B7280;">
            {_wj_html(f"※ 데이터 기준: {data_source_note}")}
          </div>
        </td>
      </tr>
      <tr>
        <th style="width:22%; padding:11px 12px; border:1px solid #D8DCE3; background-color:#FAF8F3; color:#B7791F; font-size:13.5px; font-weight:700; text-align:left; vertical-align:top;">
          {_wj_html("③ 수요-공급 갭 & 동선 시너지")}
        </th>
        <td style="width:78%; padding:11px 14px; border:1px solid #D8DCE3; background-color:#FFFFFF; font-size:13.5px; line-height:1.68; color:#1E2229; vertical-align:top;">
          <div style="margin-bottom:8px;">
            <span style="color:#B7791F; font-weight:700;">{_wj_html("▪ 수요-공급 갭(Gap) 분석:")}</span><br>
            {_wj_html(report.get("수요_공급_갭_분석", ""))}
          </div>
          <div>
            <span style="color:#B7791F; font-weight:700;">{_wj_html("▪ 1·2차 업종 동선 시너지:")}</span><br>
            {_wj_html(report.get("업종_동선_시너지_분석", ""))}
          </div>
        </td>
      </tr>
    </table>

    <!-- 추천 업종 TOP 3 섹션 타이틀 -->
    <table style="width:100%; border-collapse:collapse;">
      <tr>
        <td style="background-color:#181C24; padding:10px 16px; border-top:2px solid #1E2229; border-bottom:2px solid #DAA844;">
          <span style="color:#DAA844; font-size:14.5px; font-weight:800;">{_wj_html("④ 법적·물리적 필터링 통과 추천 업종 TOP 3")}</span>
        </td>
      </tr>
    </table>

    <table style="width:100%; border-collapse:collapse;">
      {''.join(top3_rows_html)}
      {risk_row_html}
      <tr>
        <th style="width:22%; padding:11px 12px; border:1px solid #D8DCE3; background-color:#FAF8F3; color:#B7791F; font-size:13.5px; font-weight:700; text-align:left; vertical-align:top;">
          {_wj_html("신소장 핵심 총평")}
        </th>
        <td style="width:78%; padding:11px 14px; border:1px solid #D8DCE3; background-color:#FFFFFF; font-size:13.5px; font-weight:600; line-height:1.68; color:#181C24;">
          {_wj_html(report.get("신소장_총평", ""))}
        </td>
      </tr>
    </table>

    <!-- 푸터 -->
    <table style="width:100%; border-collapse:collapse;">
      <tr>
        <td style="background-color:#181C24; padding:10px 16px; text-align:right; font-size:12px; color:#DAA844; font-weight:600;">
          {_wj_html("데이터 기반 상가 컨설팅 · 참좋은공인중개사사무소 황금터잡이 신소장")}
        </td>
      </tr>
    </table>
  </div>

<script>
async function copyReportTable() {{
  const target = document.getElementById('copy-target');
  const btn = document.getElementById('copy-report-btn');
  if (!target) return;

  const originalText = '📋 이 상권분석표 전체 복사하기 (클릭 후 블로그에 Ctrl+V)';
  let copied = false;

  try {{
    if (navigator.clipboard && window.ClipboardItem) {{
      const htmlBlob = new Blob([target.outerHTML], {{ type: 'text/html' }});
      const textBlob = new Blob([target.innerText], {{ type: 'text/plain' }});
      await navigator.clipboard.write([
        new ClipboardItem({{ 'text/html': htmlBlob, 'text/plain': textBlob }})
      ]);
      copied = true;
    }}
  }} catch (e) {{
    copied = false;
  }}

  if (!copied) {{
    try {{
      const range = document.createRange();
      range.selectNode(target);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      copied = document.execCommand('copy');
      selection.removeAllRanges();
    }} catch (e) {{
      copied = false;
    }}
  }}

  if (btn) {{
    if (copied) {{
      btn.textContent = '✅ 복사 완료! 네이버 블로그에 Ctrl+V로 붙여넣으세요';
      btn.style.backgroundColor = '#16A34A';
    }} else {{
      btn.textContent = '⚠️ 브라우저 보안 설정으로 자동 복사가 차단되었습니다 (표 영역 드래그 후 Ctrl+C)';
      btn.style.backgroundColor = '#DC2626';
    }}
    setTimeout(() => {{
      btn.textContent = originalText;
      btn.style.backgroundColor = '#2563EB';
    }}, 2800);
  }}
}}
</script>
</body>
</html>
"""
    return full_html


# -----------------------------------------------------------------------------
# 5. 출력물 B: 'gemini-sangga-ad' 스킬 3·4단계 입력용 요약 텍스트 생성기
# -----------------------------------------------------------------------------
def build_sangga_ad_summary_text(
    parsed_result: dict[str, Any],
    cross_check_warnings: list[dict[str, str]],
    stage2_result: Optional[dict[str, Any]],
    report: dict[str, Any],
    field_memo: str = "",
) -> str:
    """'gemini-sangga-ad' 스킬 3단계(상권분석 데이터) 및 4단계(신소장 인사이트) 입력용 텍스트를 생성합니다."""
    html_info = parsed_result.get("html_info", {})
    ledger = parsed_result.get("building_ledger", {})
    land_pdf = parsed_result.get("land_use_plan")
    land_auto = (stage2_result or {}).get("land_use_auto") or {}
    effective_land = land_pdf if land_pdf else (land_auto.get("land_use_plan") or {})

    facilities_rows = ((stage2_result or {}).get("facilities") or {}).get("rows") or []
    stores_info = (stage2_result or {}).get("commercial_stores") or {}
    store_rows = stores_info.get("rows") or []

    lines: list[str] = []
    lines.append("============================================================")
    lines.append("[gemini-sangga-ad 3단계 입력용: 상권분석 데이터]")
    lines.append("============================================================")
    lines.append(
        f"- 매물 소재지: {ledger.get('도로명주소') if ledger.get('도로명주소') not in ('', '미기재', None) else ledger.get('지번주소', html_info.get('소재지', '미기재'))}"
    )
    lines.append(f"- 지번 주소 / PNU: {ledger.get('지번주소', '미기재')} (PNU: {ledger.get('고유번호_PNU', '미기재')})")
    lines.append(
        f"- 면적 / 층수: 전용면적 {html_info.get('전용면적', '미기재')} / 계약면적 {html_info.get('계약면적', '미기재')} / {html_info.get('해당층_총층', '미기재')}"
    )
    lines.append(
        f"- 임대 조건: 보증금 {html_info.get('보증금', '미기재')} / 월세 {html_info.get('월세', '미기재')} / 관리비 {html_info.get('관리비', '미기재')} / 권리금 {html_info.get('권리금', '미기재')}"
    )
    lines.append(
        f"- 건축물 실제 용도 / 주구조 / 사용승인일: {ledger.get('실제_건축물용도', '미기재')} / {ledger.get('주구조', '미기재')} / {ledger.get('사용승인일', '미기재')}"
    )
    lines.append(
        f"- 토지이용계획: 용도지역({effective_land.get('용도지역', '확인 필요')}), "
        f"용도지구({effective_land.get('용도지구', '해당 없음')}), "
        f"지구단위계획({effective_land.get('지구단위계획구역_여부', '해당 없음')}), "
        f"행위제한({effective_land.get('행위제한_핵심사항', '특이사항 없음')})"
    )
    lines.append(f"- 핵심 상권 유형: {report.get('핵심_상권_유형', '')}")
    lines.append("")
    lines.append("■ 입지 및 상권 진단 3줄 요약")
    for idx, summary_line in enumerate(report.get("입지_상권_진단_3줄", []), start=1):
        lines.append(f"  {idx}. {summary_line}")

    lines.append("")
    lines.append("■ 반경 300m / 500m 핵심 집객시설 (카카오 로컬 API)")
    if facilities_rows:
        for row in facilities_rows:
            lines.append(
                f"  - {row.get('집객시설')}: 300m {row.get('반경 300m', 0)}개 / 500m {row.get('반경 500m', 0)}개 "
                f"(주요: {row.get('주요 명칭 (가까운 순)', '-')})"
            )
    else:
        lines.append("  - 조회 데이터 없음")

    lines.append("")
    lines.append(f"■ 반경별 업종 점포 수 비교 ({stores_info.get('source_label', '상권 데이터')})")
    if store_rows:
        for row in store_rows:
            lines.append(
                f"  - {row.get('업종')}: 300m {int(row.get('반경 300m', 0)):,}개 | "
                f"500m {int(row.get('반경 500m', 0)):,}개 | 1,000m {int(row.get('반경 1,000m', 0)):,}개"
            )
    else:
        lines.append("  - 조회 데이터 없음")

    # 4단계 정밀 배후·교통·인구 데이터 추가
    backdrop = (stage2_result or {}).get("precision_backdrop") or {}
    res_500 = backdrop.get("residential_500m") or {}
    bus_info = backdrop.get("bus_stops") or {}
    pop_info = backdrop.get("population") or {}
    lines.append("")
    lines.append("■ 4단계 정밀 입지·배후 데이터 (500m 주거 세대수 · 버스정류장 · 행정동 인구)")
    if res_500.get("complex_count", 0) > 0:
        lines.append(
            f"  - 반경 500m 주거단지: 총 {res_500['complex_count']}개 단지 "
            f"(실측 확인 {int(res_500.get('total_residential_units', 0)):,}세대·호 = "
            f"공동주택 {int(res_500.get('total_households', 0)):,}세대 + 오피스텔·호수 {int(res_500.get('total_officetel_units', 0)):,}호)"
        )
        top_res = [
            f"{r['주거단지명']}({r['거리(m)']}m, {r['공동주택 세대수']}세대/{r['오피스텔·호수']}호)"
            for r in (res_500.get("rows") or [])[:5]
        ]
        if top_res:
            lines.append(f"    * 주요 단지: {', '.join(top_res)}")
    else:
        lines.append("  - 반경 500m 주거단지: 조회 결과 없음")

    if bus_info.get("success"):
        lines.append(
            f"  - 버스정류장: 반경 300m {bus_info.get('count_300m', 0)}개소 / 반경 500m {bus_info.get('count_500m', 0)}개소 "
            f"(주요: {', '.join(bus_info.get('major_names') or ['-'])})"
        )
    elif bus_info.get("major_names"):
        lines.append(f"  - 인근 버스·교통 거점: {', '.join(bus_info['major_names'])}")
    else:
        lines.append("  - 버스정류장: TAGO 버스정류소 API 활용신청 대기")

    if pop_info.get("success") and pop_info.get("stats"):
        ps = pop_info["stats"]
        lines.append(
            f"  - 행정동 인구통계 ({ps.get('행정동명', '')}, 기준 {ps.get('기준년월', '')}): "
            f"총 {int(ps.get('총_인구수', 0)):,}명 / {int(ps.get('총_세대수', 0)):,}세대 "
            f"(세대당 {ps.get('세대당_인구', 0)}명, {ps.get('남녀_비율', '')})"
        )
    else:
        lines.append(
            f"  - 행정동 인구통계 ({pop_info.get('h_name', '행정동 미확인')}): 행정안전부 인구 API 활용신청 대기"
        )

    lines.append("")
    lines.append("============================================================")
    lines.append("[gemini-sangga-ad 4단계 입력용: 황금터잡이 신소장 인사이트]")
    lines.append("============================================================")
    lines.append("■ 수요-공급 갭(Gap) 분석")
    lines.append(report.get("수요_공급_갭_분석", ""))
    lines.append("")
    lines.append("■ 1·2차 업종 동선 시너지 전략")
    lines.append(report.get("업종_동선_시너지_분석", ""))
    lines.append("")
    lines.append("■ 법적·물리적 필터링 통과 추천 업종 TOP 3")
    for biz in report.get("추천_업종_TOP3", []):
        lines.append(f"  [{biz.get('순위')}위] {biz.get('업종명')}")
        lines.append(f"    - 추천 사유: {biz.get('추천_사유')}")
        lines.append(f"    - 인허가 적합성: {biz.get('인허가_적합성')}")
        lines.append(f"    - 면적(㎡)·수익성 적합성: {biz.get('수익성_및_면적_적합성')}")
        lines.append(f"    - 필수 시설 체크포인트: {biz.get('필수_시설_체크포인트')}")

    if cross_check_warnings or report.get("리스크_체크사항"):
        lines.append("")
        lines.append("■ 계약 전 필수 체크사항 (리스크)")
        for warn in cross_check_warnings:
            lines.append(
                f"  - [서류 불일치] {warn.get('항목')}: HTML({warn.get('HTML 표기')}) ↔ 건축물대장({warn.get('건축물대장 실제')})"
            )
        for risk in report.get("리스크_체크사항", []):
            lines.append(f"  - {risk}")

    if field_memo.strip():
        lines.append("")
        lines.append("■ 현장 메모 및 점주 인터뷰 요약")
        lines.append(f"  {field_memo.strip()}")

    lines.append("")
    lines.append("■ 황금터잡이 신소장 핵심 총평")
    lines.append(report.get("신소장_총평", ""))

    return _sanitize_no_pyeong("\n".join(lines))


# -----------------------------------------------------------------------------
# 6. 출력물 C: 당근마켓 부동산용 핵심 요약 (900자 내외) 생성기
# -----------------------------------------------------------------------------
def _trim_sentence(text: str, max_len: int) -> str:
    """지정 길이를 초과할 경우 문장 경계 또는 어절 단위로 자연스럽게 줄입니다."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[:max_len]
    # 마지막 마침표/공백 기준으로 자연스럽게 자르기
    for sep in (". ", "다.", "요.", " "):
        pos = cut.rfind(sep)
        if pos >= int(max_len * 0.65):
            return cut[: pos + (len(sep) if sep != " " else 0)].strip()
    return cut.rstrip(" ,·/") + "…"


def build_daangn_summary_text(
    parsed_result: dict[str, Any],
    stage2_result: Optional[dict[str, Any]],
    report: dict[str, Any],
    field_memo: str = "",
) -> str:
    """당근마켓 부동산에 바로 복사해 올릴 수 있는 900자 내외 핵심 요약본을 생성합니다."""
    html_info = parsed_result.get("html_info", {})
    ledger = parsed_result.get("building_ledger", {})
    land_pdf = parsed_result.get("land_use_plan")
    land_auto = (stage2_result or {}).get("land_use_auto") or {}
    effective_land = land_pdf if land_pdf else (land_auto.get("land_use_plan") or {})

    facilities_rows = ((stage2_result or {}).get("facilities") or {}).get("rows") or []
    stores_info = (stage2_result or {}).get("commercial_stores") or {}
    store_rows = stores_info.get("rows") or []
    backdrop = (stage2_result or {}).get("precision_backdrop") or {}
    res_500 = backdrop.get("residential_500m") or {}
    bus_info = backdrop.get("bus_stops") or {}
    pop_info = backdrop.get("population") or {}
    region_info = backdrop.get("region") or {}

    # 1) 제목
    dong_label = region_info.get("dong") or ""
    road_or_jibun = (
        ledger.get("도로명주소")
        if ledger.get("도로명주소") not in ("", "미기재", None)
        else (ledger.get("지번주소") or html_info.get("소재지", "상가 매물"))
    )
    area_str = html_info.get("전용면적", "미기재")
    floor_str = html_info.get("해당층_총층", "미기재")

    headline = (report.get("당근용_제목_한줄") or "").strip()
    if not headline:
        short_loc = f"{region_info.get('sigungu', '')} {dong_label}".strip() or road_or_jibun
        headline = f"{short_loc} 상가 임대 | 전용 {area_str} · {report.get('핵심_상권_유형', '핵심 상권')}"

    # 2) 매물 핵심 조건
    rent_parts = [
        f"보증금 {html_info.get('보증금', '미기재')}",
        f"월세 {html_info.get('월세', '미기재')}",
    ]
    if html_info.get("관리비") not in ("", "미기재", None):
        rent_parts.append(f"관리비 {html_info.get('관리비')}")
    if html_info.get("권리금") not in ("", "미기재", None):
        rent_parts.append(f"권리금 {html_info.get('권리금')}")

    use_str = ledger.get("실제_건축물용도") or html_info.get("표기된_건축물용도", "미기재")
    zoning_str = effective_land.get("용도지역", "확인 필요")
    parking_str = html_info.get("주차대수", "미기재")

    # 3) 입지·상권 핵심 팩트 압축
    fac_map = {str(r.get("집객시설", "")): r for r in facilities_rows}
    transit_bits: list[str] = []
    sw8 = fac_map.get("지하철역 (SW8)")
    if sw8 and (sw8.get("반경 500m", 0) or 0) > 0:
        first_station = str(sw8.get("주요 명칭 (가까운 순)", "")).split(",")[0].strip()
        transit_bits.append(f"지하철 {first_station}")
    if bus_info.get("success"):
        transit_bits.append(
            f"버스정류장 300m {bus_info.get('count_300m', 0)}개소(500m {bus_info.get('count_500m', 0)}개소)"
        )
    elif bus_info.get("major_names"):
        transit_bits.append(f"인근 {bus_info['major_names'][0]}")

    hp8 = fac_map.get("병원 (HP8)")
    mt1 = fac_map.get("대형마트 (MT1)")
    cs2 = fac_map.get("편의점 (CS2)")
    if mt1 and (mt1.get("반경 500m", 0) or 0) > 0:
        first_mart = str(mt1.get("주요 명칭 (가까운 순)", "")).split(",")[0].strip()
        transit_bits.append(first_mart)
    if hp8 and (hp8.get("반경 300m", 0) or 0) > 0:
        transit_bits.append(f"병원(300m) {hp8['반경 300m']}개")
    if cs2 and (cs2.get("반경 300m", 0) or 0) > 0:
        transit_bits.append(f"편의점(300m) {cs2['반경 300m']}개")

    backdrop_bits: list[str] = []
    if res_500.get("complex_count", 0) > 0:
        tot_u = int(res_500.get("total_residential_units", 0))
        if tot_u > 0:
            backdrop_bits.append(
                f"반경 500m 아파트·오피스텔 {res_500['complex_count']}개 단지(확인 {tot_u:,}세대·호)"
            )
        else:
            backdrop_bits.append(f"반경 500m 주거 {res_500['complex_count']}개 단지")
    if pop_info.get("success") and pop_info.get("stats"):
        ps = pop_info["stats"]
        backdrop_bits.append(
            f"{dong_label or ps.get('행정동명', '행정동')} 인구 {int(ps.get('총_인구수', 0)):,}명({int(ps.get('총_세대수', 0)):,}세대)"
        )

    # 반경 300m 상위 4개 업종 요약
    top_stores = sorted(
        store_rows,
        key=lambda r: int(r.get("반경 300m", 0)),
        reverse=True,
    )[:4]
    store_brief = ", ".join(
        f"{str(r['업종']).split('(')[0]} {int(r.get('반경 300m', 0))}개"
        for r in top_stores
        if int(r.get("반경 300m", 0)) > 0
    )

    diag_lines = report.get("입지_상권_진단_3줄") or []
    diag_short = _trim_sentence(diag_lines[0], 95) if diag_lines else ""

    # 4) 추천 업종 TOP 3 (1줄씩 간결하게)
    daangn_top3 = [
        line.strip() for line in (report.get("당근용_추천업종_한줄요약") or []) if line.strip()
    ]
    top3_lines: list[str] = []
    if len(daangn_top3) >= 3:
        for idx, item in enumerate(daangn_top3[:3], start=1):
            top3_lines.append(f"{idx}. {_trim_sentence(item, 68)}")
    else:
        for biz in (report.get("추천_업종_TOP3") or [])[:3]:
            reason_brief = _trim_sentence(biz.get("추천_사유", ""), 52)
            top3_lines.append(
                f"{biz.get('순위', '')}. {biz.get('업종명', '')} — {reason_brief}"
            )

    # 5) 현장 포인트 & 신소장 총평
    memo_clean = _trim_sentence(field_memo, 85) if field_memo.strip() else ""
    comment_short = _trim_sentence(report.get("신소장_총평", ""), 125)

    def _assemble(comment_limit: int, reason_limit: int, include_diag: bool) -> str:
        t3 = []
        if len(daangn_top3) >= 3:
            for idx, item in enumerate(daangn_top3[:3], start=1):
                t3.append(f"{idx}. {_trim_sentence(item, reason_limit)}")
        else:
            for biz in (report.get("추천_업종_TOP3") or [])[:3]:
                t3.append(
                    f"{biz.get('순위', '')}. {biz.get('업종명', '')} — {_trim_sentence(biz.get('추천_사유', ''), max(28, reason_limit - 16))}"
                )

        parts: list[str] = [
            f"[{_trim_sentence(headline, 50)}]",
            "",
            "■ 매물 핵심 조건",
            f"• 위치: {road_or_jibun}",
            f"• 면적/층수: 전용 {area_str} / {floor_str}",
            f"• 임대조건: {' / '.join(rent_parts)}",
            f"• 용도/주차: {use_str} · {zoning_str} · 주차 {parking_str}",
            "",
            "■ 입지·상권 핵심 팩트",
        ]
        if transit_bits:
            parts.append(f"• 교통·집객: {', '.join(transit_bits)}")
        if backdrop_bits:
            parts.append(f"• 배후 수요: {', '.join(backdrop_bits)}")
        if store_brief:
            parts.append(f"• 반경 300m 상권: {store_brief} 등 밀집")
        if include_diag and diag_short:
            parts.append(f"• 핵심 진단: {diag_short}")

        parts.append("")
        parts.append("■ 추천 업종 TOP 3 (인허가·수익성 검토)")
        parts.extend(t3)

        parts.append("")
        parts.append("■ 현장 포인트 & 신소장 한마디")
        if memo_clean:
            parts.append(f"• 현장 메모: {memo_clean}")
        if comment_short:
            parts.append(f"• {_trim_sentence(report.get('신소장_총평', ''), comment_limit)}")
        parts.append("")
        parts.append("부산 사상구 참좋은공인중개사사무소 | 황금터잡이 신소장")
        parts.append("※ 서류 확인 및 현장 안내 편하게 문의 주세요.")
        return _sanitize_no_pyeong("\n".join(parts))

    # 900자 내외(목표 800~960자)로 자동 길이 조절
    text = _assemble(comment_limit=125, reason_limit=68, include_diag=True)
    if len(text) > 980:
        text = _assemble(comment_limit=100, reason_limit=52, include_diag=False)
    if len(text) > 980:
        text = _assemble(comment_limit=75, reason_limit=40, include_diag=False)

    return text
