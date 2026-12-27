from __future__ import annotations

import json
import re
from typing import Any, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEMINI_MODEL_NAME = "gemini-3.5-flash"
GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
)


# -----------------------------------------------------------------------------
# 1. AI 종합 분석 Pydantic 스키마 (입지·상권 전 항목 + ASDIE 3종 원고 지원)
# -----------------------------------------------------------------------------
class RecommendedBusiness(BaseModel):
    순위: int = Field(description="추천 순위 (1, 2, 3)")
    업종명: str = Field(description="구체적인 추천 업종명 (예: 프리미엄 오뎅바·요리주점)")
    핵심_타깃층: str = Field(
        description="해당 업종의 핵심 소비 타깃층 (예: 퇴근 직장인·환승 유동객·인근 주거 1~2인 가구)"
    )
    추천_사유: str = Field(
        description="상권 데이터(집객시설, 300m/500m/1000m 업종 분포, 500m 배후세대, 동선 시너지)에 근거한 논리적 추천 사유"
    )
    인허가_적합성: str = Field(
        description="건축물대장 실제 용도 및 토지이용계획(용도지역·지구단위·상대보호구역 등) 기준 인허가 가능 여부 및 유의사항"
    )
    수익성_및_면적_적합성: str = Field(
        description="전용면적(㎡)과 보증금·월세·관리비·권리금 수준 대비 객단가·회전율·손익분기(BEP) 적합성 (평 단위 절대 금지)"
    )
    필수_시설_체크포인트: str = Field(
        description="주방 덕트/배기, 급배수, 전기 증설, 정화조 용량, 주차·간판 등 입점 전 필수 확인 설비 항목"
    )


class CommercialReportResult(BaseModel):
    핵심_상권_유형: str = Field(
        description="해당 입지의 상권 성격을 한 줄로 규정 (예: 사상역 초역세권 오피스·주거 복합 상권)"
    )
    블로그_도입부_요약: str = Field(
        description="황금터잡이 신소장으로서 매물의 가장 강력한 비즈니스·입지 포인트를 1~2줄로 명확히 요약 (과장 금지, 평 단위 금지)"
    )
    입지_상권_진단_3줄: list[str] = Field(
        min_length=3,
        max_length=3,
        description="집객시설, 반경 300m/500m/1,000m 업종 분포, 반경 500m 배후 세대수, 교통·행정동 인구 데이터에 기반한 핵심 3줄 요약",
    )
    수요_공급_갭_분석: str = Field(
        description="배후세대·행정동 인구·집객시설 대비 반경별 업종 점포 수의 공급 과잉·공백(Gap) 정밀 진단"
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
        description="서류 불일치 경고, 학교정화구역(상대보호구역), 층수/주차/덕트 등 계약 전 반드시 확인할 실무 체크포인트 목록",
    )
    신소장_총평: str = Field(
        description="부산 사상구 덕포동 '사상 참좋은부동산' 황금터잡이 신소장의 팩트 중심 비즈니스 파트너 어조 종합 전략 총평 (2~3문장)"
    )
    블로그_해시태그_5개: list[str] = Field(
        default_factory=list,
        description="네이버 블로그 검색 유입 극대화 해시태그 5개 (예: #사상상가임대, #괘법동상가 등 # 포함 5개)",
    )
    블로그_후보_제목_3개: list[str] = Field(
        default_factory=list,
        description="네이버 블로그 상위노출(SEO) 후보 제목 3개 (지역명+핵심입지/상권+추천업종/매물특징 조합, 평 단위 금지)",
    )
    당근_후보_제목_3개: list[str] = Field(
        default_factory=list,
        description="당근부동산 클릭을 유도하는 직관적 후보 제목 3개 (과장 배제, 38자 이내, 평 단위 금지)",
    )
    당근용_추천업종_한줄요약: list[str] = Field(
        default_factory=list,
        description="추천 업종 TOP 3를 당근부동산 본문용으로 각 42자 이내 1줄로 압축한 목록 3개",
    )
    현장_핵심_포인트: str = Field(
        default="",
        description="입력된 현장 메모/매물 대장에서 내부 관리번호(#...), 구분선(===), 연락처를 제거하고 고객에게 공개 가능한 핵심 물리적·운영 강점만 1줄(55자 이내)로 정제한 요약",
    )
    제안서용_핵심요약_5줄: list[str] = Field(
        default_factory=list,
        description=(
            "1장 고객제안서 하단 박스용 개조식(명사형 종결) 핵심 요약 4~5줄. "
            "반드시 '라벨: 핵심 수치 및 결론' 형식으로 각 줄 공백 포함 55~68자 이내 1줄 완결 작성. "
            "서술형('~입니다', '~습니다') 금지, 내부 관리번호/구분선(===) 포함 금지. "
            "예: ['교통·입지: 서부터미널(230m)·사상역(368m)·버스 10개소 인접 초역세권', "
            "'배후·수요: 1~2인 가구(세대당 1.61명)·500m 오피스텔 1,139호 밀집', "
            "'동선 시너지: 주간(병원 21·학원 10) + 야간(환승·배후) 1·2차 연계 수요', "
            "'추천 전략: 전용 36.48㎡ 소형 효율 극대화 — 특화 요리주점·1인 외식 적합', "
            "'계약 전 체크: 대장↔계약면적 실측 확인 및 상대보호구역 금지업종 제외']"
        ),
    )


# -----------------------------------------------------------------------------
# 2. 비법정 단위('평') 방지 및 텍스트 유틸리티
# -----------------------------------------------------------------------------
def _sanitize_no_pyeong(text: str) -> str:
    """비법정 단위('평')가 포함되지 않도록 법정 단위(㎡)로 정리합니다."""
    if not text:
        return ""
    cleaned = re.sub(r"\(\s*약?\s*\d+(?:\.\d+)?\s*평(?:대|형)?\s*\)", "", str(text))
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


def _trim_sentence(text: str, max_len: int) -> str:
    """지정 길이를 초과할 경우 문장 경계 또는 어절 단위로 자연스럽게 줄입니다."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[:max_len]
    for sep in (". ", "다.", "요.", " "):
        pos = cut.rfind(sep)
        if pos >= int(max_len * 0.65):
            return cut[: pos + (len(sep) if sep != " " else 0)].strip()
    return cut.rstrip(" ,·/") + "…"


def sanitize_report_dict(report: dict[str, Any]) -> dict[str, Any]:
    """리포트 딕셔너리 전체 문자열에서 비법정 단위('평')를 제거/정규화합니다."""
    sanitized = dict(report)
    for k in ("핵심_상권_유형", "블로그_도입부_요약", "수요_공급_갭_분석", "업종_동선_시너지_분석", "신소장_총평", "현장_핵심_포인트"):
        sanitized[k] = _sanitize_no_pyeong(sanitized.get(k, ""))

    for lk in (
        "입지_상권_진단_3줄",
        "리스크_체크사항",
        "블로그_해시태그_5개",
        "블로그_후보_제목_3개",
        "당근_후보_제목_3개",
        "당근용_추천업종_한줄요약",
        "제안서용_핵심요약_5줄",
    ):
        sanitized[lk] = [_sanitize_no_pyeong(item) for item in sanitized.get(lk, [])]

    cleaned_top3 = []
    for idx, biz in enumerate(sanitized.get("추천_업종_TOP3", []), start=1):
        cleaned_top3.append(
            {
                "순위": int(biz.get("순위", idx)),
                "업종명": _sanitize_no_pyeong(biz.get("업종명", "")),
                "핵심_타깃층": _sanitize_no_pyeong(biz.get("핵심_타깃층", "")),
                "추천_사유": _sanitize_no_pyeong(biz.get("추천_사유", "")),
                "인허가_적합성": _sanitize_no_pyeong(biz.get("인허가_적합성", "")),
                "수익성_및_면적_적합성": _sanitize_no_pyeong(biz.get("수익성_및_면적_적합성", "")),
                "필수_시설_체크포인트": _sanitize_no_pyeong(biz.get("필수_시설_체크포인트", "")),
            }
        )
    sanitized["추천_업종_TOP3"] = cleaned_top3
    return sanitized


# -----------------------------------------------------------------------------
# 3. Gemini AI 종합 분석 리포트 생성 (1~4단계 전 데이터 통합)
# -----------------------------------------------------------------------------
def generate_stage3_ai_report(
    api_key: str,
    parsed_result: dict[str, Any],
    cross_check_warnings: list[dict[str, str]],
    stage2_result: Optional[dict[str, Any]],
    field_memo: str = "",
    site_checklist: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """1단계 서류 + 2·4단계 API(상권·집객·앵커브랜드·500m 배후세대·버스·행정동/연령별 인구) + 현장 체크리스트를 종합 분석합니다."""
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
    age_pop_info = backdrop.get("age_population") or {}
    anchor_info = backdrop.get("anchor_brands") or {}

    context_payload = {
        "매물_임대조건_및_제원": html_info,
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
        "반경_300m_500m_검증_앵커브랜드": {
            "요약": anchor_info.get("summary", ""),
            "300m_브랜드": anchor_info.get("brands_300m") or [],
            "500m_브랜드": anchor_info.get("brands_500m") or [],
        },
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
        "행정동_연령대별_인구비중": age_pop_info.get("stats") or {
            "요약": age_pop_info.get("summary", "미조회"),
        },
        "반경_300m_500m_1000m_업종별_점포수": {
            "데이터출처": stores_info.get("source_label", ""),
            "비교표": store_rows,
        },
        "현장_미세입지_설비_시세_체크리스트": site_checklist or {},
        "현장메모_및_점주인터뷰": field_memo.strip() if field_memo.strip() else "입력 없음",
    }

    system_instruction = (
        "당신은 부산 사상구 덕포동 '사상 참좋은부동산'의 상가 전문 공인중개사 '황금터잡이 신소장'입니다.\n"
        "[필수 작성 원칙]\n"
        "1. 어조: 과장·감정적 수식어('대박', '무조건', '최고의 기회' 등)를 철저히 배제하고, "
        "오직 제공된 서류 팩트와 상권·입지 수치 데이터에 근거한 논리적이고 신뢰감 있는 '비즈니스 파트너' 어조로 작성하세요.\n"
        "2. 면적 단위 엄수: 비법정 단위인 '평'(예: 15평, 20평대, 평당, 평수)을 단 한 번도 사용하지 마세요. 모든 면적은 반드시 제곱미터(㎡)로만 표기하세요.\n"
        "3. 법적·물리적 필터링: 건축물대장의 실제 건축물용도, 토지이용계획(용도지역·지구단위·상대보호구역), 해당 층수 및 전용면적(㎡), "
        "보증금·월세·관리비·권리금 부담 수준, 선택된 현장 미세입지·설비·시세 체크리스트를 종합 검증해 인허가와 수익성이 성립하는 추천 업종 TOP 3를 도출하세요.\n"
        "4. 입지·상권 데이터 생략 금지: 반경 300m/500m/1,000m 업종 점포 수, 6종 집객시설, 검증된 앵커 브랜드(스타벅스·올리브영·다이소 등), "
        "반경 500m 실측 주거 배후 세대수, 버스정류장 수, 행정동 총인구 및 주력 연령층(20~30대/40~50대/60대+ 비중)을 구체적 수치로 인용해 분석하세요.\n"
        "5. 서류 불일치 경고가 있거나 반경 200m 이내 학교가 감지된 경우, 리스크_체크사항과 인허가_적합성에 명확히 반영하세요.\n"
        "6. 사무소 주소·등록번호·전화번호 블록, 내부 관리번호(#부상임...), 구분선(===), "
        "그리고 임대인·임차인의 이름·전화번호·통신사·출입 비밀번호·내부 상담 기록은 고객용 원고와 제안서에 절대 노출하지 마세요.\n"
        "7. 제안서용_핵심요약_5줄은 반드시 긴 서술형('~입니다/~습니다') 대신 한눈에 읽히는 짧은 개조식('라벨: 핵심 수치 → 결론', 각 줄 65자 이내)으로 작성하세요."
    )

    prompt = (
        "아래 수집된 상가 매물 서류, 2·4단계 입지·상권·배후 API 데이터, 현장 메모를 종합하여 "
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
                            response_schema=CommercialReportResult,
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

    parsed: Optional[CommercialReportResult] = None
    if getattr(response, "parsed", None) is not None:
        if isinstance(response.parsed, CommercialReportResult):
            parsed = response.parsed
        else:
            parsed = CommercialReportResult.model_validate(response.parsed)

    if parsed is None:
        if not response.text:
            raise ValueError("Gemini API로부터 유효한 리포트 JSON 응답을 받지 못했습니다.")
        parsed = CommercialReportResult.model_validate_json(response.text)

    return sanitize_report_dict(parsed.model_dump())


# -----------------------------------------------------------------------------
# 공통 데이터 추출 헬퍼 (중복 제거용)
# -----------------------------------------------------------------------------
def _first_valid(*values: Any, default: str = "미기재") -> str:
    invalid = {"", "미기재", "-", "없음", "해당 없음", "null", "N/A", "None"}
    for val in values:
        s = str(val or "").strip()
        if s and s not in invalid:
            return s
    return default


def _extract_public_item_no(parsed_result: dict[str, Any], field_memo: str = "") -> str:
    """대외용 원고에 노출할 관리 매물번호를 추출하며 앞의 #, ## 기호는 제거합니다."""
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


def _extract_common_context(
    parsed_result: dict[str, Any],
    stage2_result: Optional[dict[str, Any]],
) -> dict[str, Any]:
    html_info = parsed_result.get("html_info") or {}
    raw_ledger = parsed_result.get("building_ledger") or {}
    geocode = (stage2_result or {}).get("geocode") or {}
    bld_auto = ((stage2_result or {}).get("building_info_auto") or {}).get("info") or {}

    ledger = {
        **raw_ledger,
        "지번주소": _first_valid(
            raw_ledger.get("지번주소"), bld_auto.get("지번주소"), geocode.get("jibun_address"), html_info.get("소재지")
        ),
        "도로명주소": _first_valid(
            raw_ledger.get("도로명주소"), bld_auto.get("도로명주소"), geocode.get("road_address"), raw_ledger.get("지번주소"), html_info.get("소재지")
        ),
        "실제_건축물용도": _first_valid(
            raw_ledger.get("실제_건축물용도"), bld_auto.get("실제_건축물용도"), html_info.get("표기된_건축물용도")
        ),
        "사용승인일": _first_valid(
            raw_ledger.get("사용승인일"), bld_auto.get("사용승인일"), html_info.get("사용승인일")
        ),
        "주구조": _first_valid(raw_ledger.get("주구조"), bld_auto.get("주구조")),
    }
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
    age_pop_info = backdrop.get("age_population") or {}
    anchor_info = backdrop.get("anchor_brands") or {}
    region_info = backdrop.get("region") or {}

    dong_only = _first_valid(
        f"{region_info.get('sido', '')} {region_info.get('sigungu', '')} {region_info.get('dong', '')}".strip(),
        ledger.get("지번주소"),
        html_info.get("소재지"),
    )
    full_addr = _first_valid(
        ledger.get("도로명주소"),
        ledger.get("지번주소"),
        geocode.get("matched_address"),
        html_info.get("소재지"),
    )

    return {
        "html_info": html_info,
        "ledger": ledger,
        "effective_land": effective_land,
        "facilities_rows": facilities_rows,
        "stores_info": stores_info,
        "store_rows": store_rows,
        "res_500": res_500,
        "bus_info": bus_info,
        "pop_info": pop_info,
        "age_pop_info": age_pop_info,
        "anchor_info": anchor_info,
        "region_info": region_info,
        "dong_only": dong_only,
        "full_addr": full_addr,
    }


# -----------------------------------------------------------------------------
# 4. 출력물 1: 네이버블로그용 텍스트 (ASDIE 연동 · 지도/사무소 정보 블록 제외)
# -----------------------------------------------------------------------------
def build_naver_blog_text(
    parsed_result: dict[str, Any],
    cross_check_warnings: list[dict[str, str]],
    stage2_result: Optional[dict[str, Any]],
    report: dict[str, Any],
    field_memo: str = "",
) -> str:
    """gemini-sangga-ad 지침에 맞춘 네이버 블로그 포스팅용 텍스트(지도·하단 사무소 카드 제외)를 생성합니다."""
    ctx = _extract_common_context(parsed_result, stage2_result)
    h = ctx["html_info"]
    l = ctx["ledger"]
    land = ctx["effective_land"]
    res_500 = ctx["res_500"]
    bus_info = ctx["bus_info"]
    pop_info = ctx["pop_info"]
    top3 = report.get("추천_업종_TOP3") or []
    top3_names = ", ".join(b.get("업종명", "") for b in top3 if b.get("업종명"))

    intro = report.get("블로그_도입부_요약") or report.get("신소장_총평", "")
    lines: list[str] = []

    # 1) 도입부
    lines.append("안녕하세요. 부산 사상구 덕포동 '사상 참좋은부동산' 황금터잡이 신소장입니다.")
    lines.append(intro)
    lines.append("")

    # 2) 매물 핵심 제원표 (마크다운 표, ㎡만 표기)
    lines.append("## 1. 매물 핵심 제원")
    lines.append("| 항목 | 내용 |")
    lines.append("| :--- | :--- |")
    pub_item_no = _extract_public_item_no(parsed_result, field_memo)
    if pub_item_no:
        lines.append(f"| 매물번호 | {pub_item_no} |")
    lines.append(f"| 소재지 | {ctx['dong_only']} |")
    lines.append(
        f"| 전용면적 / 계약면적 | 전용 {h.get('전용면적', '미기재')} / 계약 {h.get('계약면적', '미기재')} |"
    )
    lines.append(f"| 해당층 / 전체층 | {h.get('해당층_총층', '미기재')} |")
    lines.append(
        f"| 보증금 / 월세 (관리비) | 보증금 {h.get('보증금', '미기재')} / 월세 {h.get('월세', '미기재')} (관리비 {h.get('관리비', '미기재')}) |"
    )
    lines.append(f"| 권리금 | {h.get('권리금', '미기재')} |")
    lines.append(f"| 건축물 실제 용도 | {l.get('실제_건축물용도', h.get('표기된_건축물용도', '미기재'))} |")
    lines.append(f"| 용도지역 | {land.get('용도지역', '확인 필요')} |")
    lines.append(f"| 주차 가능 여부 | {h.get('주차대수', '미기재')} |")
    lines.append(f"| 핵심 추천 업종 TOP 3 | {top3_names or '하단 상세 분석 참고'} |")
    lines.append("")

    # 3) ASDIE 현장 사진 배치 가이드
    lines.append("## 2. 현장 사진 브리핑 (ASDIE 사진 작업 연동 위치)")
    lines.append("[📷 사진 삽입: 건물 외관 및 전면 가시성 사진]")
    lines.append("- (ASDIE에서 외관·간판 가시성 및 진입 동선 요약 삽입)")
    lines.append("[📷 사진 삽입: 내부 홀 구조 및 층고 사진]")
    lines.append("- (ASDIE에서 전용면적 활용도·내부 컨디션 요약 삽입)")
    lines.append("[📷 사진 삽입: 주방·설비·화장실 사진]")
    lines.append("- (ASDIE에서 급배수·덕트·전기 등 설비 상태 요약 삽입)")
    lines.append("[📷 사진 삽입: 주변 도로 및 인근 상권 전경 사진]")
    lines.append("- (ASDIE에서 보행 동선 및 주차 접근성 요약 삽입)")
    lines.append("")

    # 4) 상권 및 입지 정밀 분석 (생략 없이 전 데이터 반영)
    lines.append(f"## 3. 상권 및 입지 정밀 분석 ({report.get('핵심_상권_유형', '')})")
    lines.append("### ① 입지·상권 핵심 3줄 진단")
    for idx, diag in enumerate(report.get("입지_상권_진단_3줄") or [], start=1):
        lines.append(f"{idx}. {diag}")
    lines.append("")

    lines.append("### ② 교통·집객시설 및 배후 주거·인구 데이터")
    if ctx["facilities_rows"]:
        for row in ctx["facilities_rows"]:
            lines.append(
                f"- {row.get('집객시설')}: 반경 300m {row.get('반경 300m', 0)}개 / 반경 500m {row.get('반경 500m', 0)}개 "
                f"(주요: {row.get('주요 명칭 (가까운 순)', '-')})"
            )
    if bus_info.get("success"):
        lines.append(
            f"- 버스정류장(TAGO 실측): 반경 300m {bus_info.get('count_300m', 0)}개소 / 반경 500m {bus_info.get('count_500m', 0)}개소 "
            f"(주요: {', '.join(bus_info.get('major_names') or ['-'])})"
        )
    if res_500.get("complex_count", 0) > 0:
        lines.append(
            f"- 반경 500m 배후 주거단지: 총 {res_500['complex_count']}개 단지 탐색 · "
            f"근접 {res_500.get('verified_complex_count', 0)}개 단지 실측 총 {int(res_500.get('total_residential_units', 0)):,}세대·호 "
            f"(공동주택 {int(res_500.get('total_households', 0)):,}세대 + 오피스텔·호수 {int(res_500.get('total_officetel_units', 0)):,}호)"
        )
        top_res = [
            f"{r['주거단지명']}({r['거리(m)']}m, {r['공동주택 세대수']}세대/{r['오피스텔·호수']}호)"
            for r in (res_500.get("rows") or [])[:5]
        ]
        if top_res:
            lines.append(f"  · 주요 배후 단지: {', '.join(top_res)}")
    if pop_info.get("success") and pop_info.get("stats"):
        ps = pop_info["stats"]
        lines.append(
            f"- 행정동 주민등록 인구통계 ({ps.get('행정동명', '')}, {ps.get('기준년월', '')} 기준): "
            f"총 {int(ps.get('총_인구수', 0)):,}명 / {int(ps.get('총_세대수', 0)):,}세대 "
            f"(세대당 {ps.get('세대당_인구', 0)}명, {ps.get('남녀_비율', '')})"
        )
    age_pop = ctx.get("age_pop_info") or {}
    if age_pop.get("success") and age_pop.get("summary"):
        lines.append(f"- 행정동 연령대별 인구 비중: {age_pop['summary']}")
    anchor = ctx.get("anchor_info") or {}
    if anchor.get("success") and anchor.get("summary"):
        lines.append(f"- 검증된 앵커 브랜드: {anchor['summary']}")
    lines.append("")

    lines.append(f"### ③ 반경별 업종 점포 분포 ({ctx['stores_info'].get('source_label', '상권 데이터')})")
    if ctx["store_rows"]:
        lines.append("| 업종 | 반경 300m | 반경 500m | 반경 1,000m |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for r in ctx["store_rows"]:
            lines.append(
                f"| {r.get('업종')} | {int(r.get('반경 300m', 0)):,}개 | {int(r.get('반경 500m', 0)):,}개 | {int(r.get('반경 1,000m', 0)):,}개 |"
            )
    lines.append("")
    lines.append(f"- **수요-공급 갭(Gap) 분석:** {report.get('수요_공급_갭_분석', '')}")
    lines.append(f"- **1·2차 업종 동선 시너지:** {report.get('업종_동선_시너지_분석', '')}")
    lines.append("")

    # 5) 추천 업종 TOP 3 비교표 & 신소장 비즈니스 인사이트
    lines.append("## 4. 데이터 기반 추천 업종 TOP 3 & 신소장 비즈니스 인사이트")
    lines.append("| 순위 | 추천 업종 | 핵심 타깃층 | 추천 핵심 근거 |")
    lines.append("| :---: | :--- | :--- | :--- |")
    for b in top3:
        lines.append(
            f"| TOP {b.get('순위', '')} | {b.get('업종명', '')} | {b.get('핵심_타깃층', '-')} | {_trim_sentence(b.get('추천_사유', ''), 65)} |"
        )
    lines.append("")

    for b in top3:
        lines.append(f"### [TOP {b.get('순위', '')}] {b.get('업종명', '')}")
        lines.append(f"- **상권 데이터·동선 시너지 근거:** {b.get('추천_사유', '')}")
        lines.append(f"- **물리적 스펙(㎡)·임대료 적합성:** {b.get('수익성_및_면적_적합성', '')}")
        lines.append(f"- **인허가 적합성:** {b.get('인허가_적합성', '')}")
        lines.append(f"- **필수 시설 체크포인트:** {b.get('필수_시설_체크포인트', '')}")
        lines.append("")

    public_blog_memo = (report.get("현장_핵심_포인트") or "").strip()
    if public_blog_memo and not re.search(r"01[016789][-\s.]?\d{3,4}[-\s.]?\d{4}|비밀번호|비번", public_blog_memo):
        lines.append("### 현장 특징 및 운영 포인트")
        lines.append(public_blog_memo)
        lines.append("")

    if cross_check_warnings or report.get("리스크_체크사항"):
        lines.append("### 창업·계약 전 필수 확인 사항")
        for w in cross_check_warnings:
            lines.append(
                f"- [서류 확인] {w.get('항목')}: 표기({w.get('HTML 표기')}) ↔ 건축물대장({w.get('건축물대장 실제')})"
            )
        for rk in report.get("리스크_체크사항") or []:
            lines.append(f"- {rk}")
        lines.append("")

    lines.append("### 황금터잡이 신소장 핵심 전략")
    lines.append(report.get("신소장_총평", ""))
    lines.append("")

    # 6) 고정 클로징 문구 (지도 및 사무소 정보 블록은 템플릿 사용으로 제외)
    lines.append('항상 당신이 되어봅니다! 이상 "사상 참좋은부동산" 황금터잡이 신소장이었습니다')
    lines.append("")

    # 7) 해시태그 5개 & 상위 노출 후보 제목 3개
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


# -----------------------------------------------------------------------------
# 5. 출력물 2: 네이버광고용 텍스트 (네이버부동산 매물 상세설명 · ASDIE 연동)
# -----------------------------------------------------------------------------
def build_naver_ad_text(
    parsed_result: dict[str, Any],
    cross_check_warnings: list[dict[str, str]],
    stage2_result: Optional[dict[str, Any]],
    report: dict[str, Any],
    field_memo: str = "",
) -> str:
    """네이버부동산 매물 상세설명 및 ASDIE 네이버 광고 작성용 간결·팩트 중심 텍스트를 생성합니다."""
    ctx = _extract_common_context(parsed_result, stage2_result)
    h = ctx["html_info"]
    l = ctx["ledger"]
    land = ctx["effective_land"]
    res_500 = ctx["res_500"]
    bus_info = ctx["bus_info"]
    pop_info = ctx["pop_info"]
    fac_map = {str(r.get("집객시설", "")): r for r in ctx["facilities_rows"]}
    top3 = report.get("추천_업종_TOP3") or []

    lines: list[str] = []
    lines.append(f"■ {ctx['dong_only']} | {report.get('핵심_상권_유형', '상가 임대')}")
    lines.append(report.get("블로그_도입부_요약") or report.get("신소장_총평", ""))
    lines.append("")

    lines.append("[1. 매물 기본 제원]")
    pub_item_no = _extract_public_item_no(parsed_result, field_memo)
    if pub_item_no:
        lines.append(f"- 매물번호: {pub_item_no}")
    lines.append(f"- 위치: {ctx['full_addr']}")
    lines.append(f"- 면적/층수: 전용 {h.get('전용면적', '미기재')} (계약 {h.get('계약면적', '미기재')}) / {h.get('해당층_총층', '미기재')}")
    lines.append(
        f"- 임대조건: 보증금 {h.get('보증금', '미기재')} / 월세 {h.get('월세', '미기재')} / 관리비 {h.get('관리비', '미기재')} / 권리금 {h.get('권리금', '미기재')}"
    )
    lines.append(
        f"- 용도/구조: {l.get('실제_건축물용도', '미기재')} / {land.get('용도지역', '확인 필요')} / 주차 {h.get('주차대수', '미기재')} / 사용승인 {l.get('사용승인일', '미기재')}"
    )
    lines.append("")

    lines.append("[2. 입지·교통·배후 수요 팩트]")
    sw8 = fac_map.get("지하철역 (SW8)")
    if sw8 and (sw8.get("반경 500m", 0) or 0) > 0:
        lines.append(f"- 지하철: {sw8.get('주요 명칭 (가까운 순)', '-')}")
    if bus_info.get("success"):
        lines.append(
            f"- 버스정류장: 반경 300m {bus_info.get('count_300m', 0)}개소 / 500m {bus_info.get('count_500m', 0)}개소 "
            f"({', '.join((bus_info.get('major_names') or [])[:3])})"
        )
    if res_500.get("complex_count", 0) > 0:
        lines.append(
            f"- 배후 주거(500m): {res_500['complex_count']}개 단지 · 확인 {int(res_500.get('total_residential_units', 0)):,}세대·호 "
            f"(공동주택 {int(res_500.get('total_households', 0)):,} / 오피스텔 {int(res_500.get('total_officetel_units', 0)):,})"
        )
    if pop_info.get("success") and pop_info.get("stats"):
        ps = pop_info["stats"]
        age_pop = ctx.get("age_pop_info") or {}
        age_suffix = f" | {age_pop['summary']}" if age_pop.get("success") and age_pop.get("summary") else ""
        lines.append(
            f"- 행정동 인구({ps.get('행정동명', '')}): {int(ps.get('총_인구수', 0)):,}명 / {int(ps.get('총_세대수', 0)):,}세대{age_suffix}"
        )
    anchor = ctx.get("anchor_info") or {}
    if anchor.get("success") and anchor.get("brands_300m"):
        lines.append(f"- 300m 앵커 브랜드: {', '.join(anchor['brands_300m'][:5])}")
    fac_brief = []
    for k_lbl, s_lbl in [("병원 (HP8)", "병원"), ("학원 (AC5)", "학원"), ("대형마트 (MT1)", "대형마트"), ("편의점 (CS2)", "편의점")]:
        it = fac_map.get(k_lbl)
        if it:
            fac_brief.append(f"{s_lbl} 300m {it.get('반경 300m', 0)}개")
    if fac_brief:
        lines.append(f"- 핵심 집객시설: {' · '.join(fac_brief)}")
    lines.append("")

    lines.append("[3. 상권 분석 및 추천 업종 TOP 3]")
    top_stores = sorted(ctx["store_rows"], key=lambda r: int(r.get("반경 300m", 0)), reverse=True)[:5]
    if top_stores:
        s_txt = ", ".join(f"{str(r['업종']).split('(')[0]} {int(r.get('반경 300m', 0))}개" for r in top_stores)
        lines.append(f"- 반경 300m 주요 업종: {s_txt}")
    lines.append(f"- 상권 갭/동선 포인트: {_trim_sentence(report.get('수요_공급_갭_분석', ''), 110)}")
    for b in top3:
        lines.append(
            f"- TOP {b.get('순위', '')}. {b.get('업종명', '')}: {_trim_sentence(b.get('추천_사유', ''), 75)} "
            f"(체크: {_trim_sentence(b.get('필수_시설_체크포인트', ''), 45)})"
        )
    lines.append("")

    public_memo = (report.get("현장_핵심_포인트") or "").strip()
    if public_memo and re.search(r"01[016789][-\s.]?\d{3,4}[-\s.]?\d{4}|비밀번호|비번", public_memo):
        public_memo = ""
    if (
        not public_memo
        and field_memo.strip()
        and "===" not in field_memo
        and "등록 대장" not in field_memo
        and not re.search(r"01[016789][-\s.]?\d{3,4}[-\s.]?\d{4}|비밀번호|비번|임대인|임차인", field_memo)
    ):
        public_memo = _trim_sentence(field_memo, 120)
    if public_memo:
        lines.append("[4. 현장 특징 및 점주 확인 사항]")
        lines.append(f"- {public_memo}")
        lines.append("")

    if cross_check_warnings or report.get("리스크_체크사항"):
        lines.append("[계약 전 확인 포인트]")
        for w in cross_check_warnings:
            lines.append(f"- {w.get('항목')}: 표기({w.get('HTML 표기')}) ↔ 대장({w.get('건축물대장 실제')})")
        for rk in (report.get("리스크_체크사항") or [])[:3]:
            lines.append(f"- {rk}")

    return _sanitize_no_pyeong("\n".join(lines).strip())


# -----------------------------------------------------------------------------
# 6. 출력물 3: 당근광고용 텍스트 (후보 제목 3개 + 본문 900~950자 이내 · 사무소 블록 제외)
# -----------------------------------------------------------------------------
def build_daangn_ad_text(
    parsed_result: dict[str, Any],
    stage2_result: Optional[dict[str, Any]],
    report: dict[str, Any],
    field_memo: str = "",
) -> tuple[str, int]:
    """당근부동산 광고글(후보 제목 3개 + 공백 포함 950자 이내 본문, 사무소 카드 제외)과 본문 글자 수를 반환합니다."""
    ctx = _extract_common_context(parsed_result, stage2_result)
    h = ctx["html_info"]
    l = ctx["ledger"]
    land = ctx["effective_land"]
    res_500 = ctx["res_500"]
    bus_info = ctx["bus_info"]
    pop_info = ctx["pop_info"]
    region_info = ctx["region_info"]
    fac_map = {str(r.get("집객시설", "")): r for r in ctx["facilities_rows"]}

    dong_label = region_info.get("dong") or ""
    area_str = h.get("전용면적", "미기재")
    floor_str = h.get("해당층_총층", "미기재")

    rent_parts = [f"보증금 {h.get('보증금', '미기재')}", f"월세 {h.get('월세', '미기재')}"]
    if h.get("관리비") not in ("", "미기재", None):
        rent_parts.append(f"관리비 {h.get('관리비')}")
    if h.get("권리금") not in ("", "미기재", None):
        rent_parts.append(f"권리금 {h.get('권리금')}")

    use_str = l.get("실제_건축물용도") or h.get("표기된_건축물용도", "미기재")
    zoning_str = land.get("용도지역", "확인 필요")
    parking_str = h.get("주차대수", "미기재")

    # 입지·교통·배후 압축
    transit_bits: list[str] = []
    sw8 = fac_map.get("지하철역 (SW8)")
    if sw8 and (sw8.get("반경 500m", 0) or 0) > 0:
        transit_bits.append(f"지하철 {str(sw8.get('주요 명칭 (가까운 순)', '')).split(',')[0].strip()}")
    if bus_info.get("success"):
        transit_bits.append(f"버스정류장 300m {bus_info.get('count_300m', 0)}개소(500m {bus_info.get('count_500m', 0)}개소)")
    mt1 = fac_map.get("대형마트 (MT1)")
    hp8 = fac_map.get("병원 (HP8)")
    if mt1 and (mt1.get("반경 500m", 0) or 0) > 0:
        transit_bits.append(str(mt1.get("주요 명칭 (가까운 순)", "")).split(",")[0].strip())
    if hp8 and (hp8.get("반경 300m", 0) or 0) > 0:
        transit_bits.append(f"병원(300m) {hp8['반경 300m']}개")

    backdrop_bits: list[str] = []
    if res_500.get("complex_count", 0) > 0:
        tot_u = int(res_500.get("total_residential_units", 0))
        if tot_u > 0:
            backdrop_bits.append(f"반경 500m 주거 {res_500['complex_count']}개 단지(확인 {tot_u:,}세대·호)")
        else:
            backdrop_bits.append(f"반경 500m 주거 {res_500['complex_count']}개 단지")
    if pop_info.get("success") and pop_info.get("stats"):
        ps = pop_info["stats"]
        age_pop = ctx.get("age_pop_info") or {}
        age_txt = f" ({age_pop['summary']})" if (age_pop.get("success") and age_pop.get("summary")) else ""
        backdrop_bits.append(f"{dong_label or ps.get('행정동명', '행정동')} 인구 {int(ps.get('총_인구수', 0)):,}명{age_txt}")
    anchor = ctx.get("anchor_info") or {}
    anchor_line = anchor.get("summary", "") if anchor.get("success") else ""

    top_stores = sorted(ctx["store_rows"], key=lambda r: int(r.get("반경 300m", 0)), reverse=True)[:4]
    store_brief = ", ".join(
        f"{str(r['업종']).split('(')[0]} {int(r.get('반경 300m', 0))}개"
        for r in top_stores
        if int(r.get("반경 300m", 0)) > 0
    )

    daangn_top3 = [x.strip() for x in (report.get("당근용_추천업종_한줄요약") or []) if x.strip()]
    diag_lines = report.get("입지_상권_진단_3줄") or []
    public_memo = (report.get("현장_핵심_포인트") or "").strip()
    if public_memo and re.search(r"01[016789][-\s.]?\d{3,4}[-\s.]?\d{4}|비밀번호|비번", public_memo):
        public_memo = ""
    if (
        not public_memo
        and field_memo.strip()
        and "===" not in field_memo
        and "등록 대장" not in field_memo
        and not re.search(r"01[016789][-\s.]?\d{3,4}[-\s.]?\d{4}|비밀번호|비번|임대인|임차인", field_memo)
    ):
        public_memo = _trim_sentence(field_memo, 75)
    memo_clean = _trim_sentence(public_memo, 75) if public_memo else ""
    hook_line = _trim_sentence(report.get("블로그_도입부_요약") or report.get("핵심_상권_유형", ""), 70)

    def _assemble_body(reason_limit: int, comment_limit: int, include_diag: bool) -> str:
        t3: list[str] = []
        if len(daangn_top3) >= 3:
            for idx, item in enumerate(daangn_top3[:3], start=1):
                t3.append(f"{idx}. {_trim_sentence(item, reason_limit)}")
        else:
            for biz in (report.get("추천_업종_TOP3") or [])[:3]:
                t3.append(
                    f"{biz.get('순위', '')}. {biz.get('업종명', '')} — {_trim_sentence(biz.get('추천_사유', ''), max(26, reason_limit - 16))}"
                )

        pub_item_no = _extract_public_item_no(parsed_result, field_memo)
        spec_lines = [
            "■ 매물 기본 스펙",
            *( [f"• 매물번호: {pub_item_no}"] if pub_item_no else [] ),
            f"• 위치: {ctx['full_addr']}",
            f"• 면적/층수: 전용 {area_str} / {floor_str}",
            f"• 임대조건: {' / '.join(rent_parts)}",
            f"• 용도/주차: {use_str} · {zoning_str} · 주차 {parking_str}",
        ]
        body: list[str] = [
            f"📌 {hook_line}",
            "",
            *spec_lines,
            "",
            "■ 입지·상권 핵심 강점",
        ]
        if transit_bits:
            body.append(f"• 교통·집객: {', '.join(transit_bits)}")
        if backdrop_bits:
            body.append(f"• 배후 수요: {', '.join(backdrop_bits)}")
        if anchor_line:
            body.append(f"• 앵커 상권: {anchor_line}")
        if store_brief:
            body.append(f"• 반경 300m 상권: {store_brief} 등 밀집")
        if include_diag and diag_lines:
            body.append(f"• 핵심 진단: {_trim_sentence(diag_lines[0], 85)}")
        if memo_clean:
            body.append(f"• 현장 포인트: {memo_clean}")

        body.append("")
        body.append("■ 추천 업종 TOP 3 (인허가·수익성 검토)")
        body.extend(t3)

        summary_line = _trim_sentence(report.get("신소장_총평", ""), comment_limit)
        if summary_line:
            body.append("")
            body.append(f"💡 {summary_line}")

        return _sanitize_no_pyeong("\n".join(body).strip())

    # 본문 공백 포함 950자 이내 엄수 (목표 820~930자)
    body_text = _assemble_body(reason_limit=64, comment_limit=120, include_diag=True)
    if len(body_text) > 940:
        body_text = _assemble_body(reason_limit=50, comment_limit=95, include_diag=False)
    if len(body_text) > 940:
        body_text = _assemble_body(reason_limit=38, comment_limit=70, include_diag=False)

    # 당근 후보 제목 3개
    cand_titles = (report.get("당근_후보_제목_3개") or [])[:3]
    if not cand_titles:
        short_loc = f"{region_info.get('sigungu', '')} {dong_label}".strip() or ctx["dong_only"]
        cand_titles = [
            f"{short_loc} 전용 {area_str} {floor_str} 상가 임대",
            f"{short_loc} 핵심 상권 상가 | 보증금 {h.get('보증금', '')} / 월세 {h.get('월세', '')}",
            f"{short_loc} 배후 탄탄한 상가 ({use_str})",
        ]

    header_lines = ["[당근 광고 후보 제목 3개]"]
    for idx, t in enumerate(cand_titles, start=1):
        header_lines.append(f"{idx}. {t}")
    header_lines.append("")
    header_lines.append(f"[당근 광고 본문 — 공백 포함 {len(body_text)}자]")
    header_lines.append(body_text)

    full_daangn = _sanitize_no_pyeong("\n".join(header_lines).strip())
    return full_daangn, len(body_text)


# -----------------------------------------------------------------------------
# 7. ASDIE 3종 통합 텍스트 결합 (네이버블로그용 / 네이버광고용 / 당근광고용)
# -----------------------------------------------------------------------------
def build_combined_asdie_text(
    blog_text: str,
    naver_ad_text: str,
    daangn_text: str,
) -> str:
    """네이버블로그용 / 네이버광고용 / 당근광고용 3종을 ASDIE용 단일 텍스트로 정렬 결합합니다."""
    sections = [
        "============================================================",
        "[1. 네이버블로그용]",
        "============================================================",
        blog_text.strip(),
        "",
        "============================================================",
        "[2. 네이버광고용]",
        "============================================================",
        naver_ad_text.strip(),
        "",
        "============================================================",
        "[3. 당근광고용]",
        "============================================================",
        daangn_text.strip(),
    ]
    return "\n".join(sections).strip()
