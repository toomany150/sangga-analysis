from __future__ import annotations

import hmac
import io
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

from api_service import run_stage2_external_analysis
from report_service import (
    build_daangn_summary_text,
    build_naver_blog_html,
    build_sangga_ad_summary_text,
    generate_stage3_ai_report,
)

# -----------------------------------------------------------------------------
# 1. 환경 설정 및 페이지 기본 구성
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

st.set_page_config(
    page_title="참좋은부동산 상가 상권·업종 통합분석기",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

GEMINI_MODEL_NAME = "gemini-3.5-flash"
GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-flash-latest")

# HTML 줄바꿈 방지 및 보이지 않는 유니코드 제어 문자 제거 패턴
INVISIBLE_UNICODE_PATTERN = re.compile(r"[\u2060\u200b\u200c\u200d\ufeff\u00ad]")


def get_secret(key: str, default: str = "") -> str:
    """환경변수(.env) 또는 st.secrets에서 설정값을 안전하게 조회합니다."""
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()

    try:
        if key in st.secrets:
            secret_val = str(st.secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        # 로컬 실행 시 .streamlit/secrets.toml 이 없으면 예외가 발생할 수 있음
        pass

    return default


def init_session_state() -> None:
    """다중 사용자 동시 접속 시 데이터 격리를 위해 모든 상태를 세션 단위로 초기화합니다."""
    defaults: dict[str, Any] = {
        "authenticated": False,
        "auth_error": "",
        "extracted_raw": None,
        "parsed_result": None,
        "cross_check_warnings": [],
        "stage2_result": None,
        "stage3_report": None,
        "stage3_error": "",
        "blog_html": "",
        "sangga_ad_text": "",
        "daangn_text": "",
        "analysis_status": None,  # "success" | "no_api_key" | "error"
        "analysis_message": "",
        "field_memo": "",
        "uploader_reset_nonce": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_analysis_state() -> None:
    """현재 접속 사용자의 분석 데이터만 초기화합니다."""
    st.session_state["extracted_raw"] = None
    st.session_state["parsed_result"] = None
    st.session_state["cross_check_warnings"] = []
    st.session_state["stage2_result"] = None
    st.session_state["stage3_report"] = None
    st.session_state["stage3_error"] = ""
    st.session_state["blog_html"] = ""
    st.session_state["sangga_ad_text"] = ""
    st.session_state["daangn_text"] = ""
    st.session_state["analysis_status"] = None
    st.session_state["analysis_message"] = ""
    st.session_state["field_memo"] = ""
    st.session_state["uploader_reset_nonce"] += 1


# -----------------------------------------------------------------------------
# 2. Pydantic 구조화 추출 스키마
# -----------------------------------------------------------------------------
class HtmlListingInfo(BaseModel):
    소재지: str = Field(default="미기재", description="중개대상물 소재지 주소")
    전용면적: str = Field(default="미기재", description="전용면적(㎡), 단위 포함 표기")
    계약면적: str = Field(default="미기재", description="계약면적(㎡), 단위 포함 표기")
    해당층_총층: str = Field(default="미기재", description="해당층/총층 (예: 1층 / 5층)")
    보증금: str = Field(default="미기재", description="보증금 금액")
    월세: str = Field(default="미기재", description="월세 금액")
    관리비: str = Field(default="미기재", description="관리비 금액 및 포함 항목")
    권리금: str = Field(default="미기재", description="권리금 금액 또는 유무")
    주차대수: str = Field(default="미기재", description="총 주차대수 또는 세대당 주차대수")
    표기된_건축물용도: str = Field(default="미기재", description="HTML에 표기된 건축물 용도")
    사용승인일: str = Field(default="미기재", description="HTML에 표기된 사용승인일")


class BuildingLedgerInfo(BaseModel):
    지번주소: str = Field(
        default="미기재",
        description="정확한 지번 주소 (시/구/동/번지 포함)",
    )
    도로명주소: str = Field(default="미기재", description="건축물대장상 도로명주소")
    고유번호_PNU: str = Field(
        default="미기재",
        description="19자리 고유번호(PNU). 하이픈(-) 및 공백을 제거한 숫자 19자리",
    )
    실제_건축물용도: str = Field(
        default="미기재",
        description="건축물대장상 실제 건축물 용도 (주용도 및 해당 층·호별 용도 요약)",
    )
    사용승인일: str = Field(default="미기재", description="건축물대장상 실제 사용승인일")
    주구조: str = Field(default="미기재", description="건축물 주구조 (예: 철근콘크리트구조)")


class LandUsePlanInfo(BaseModel):
    용도지역: str = Field(default="미기재", description="국토계획법상 용도지역")
    용도지구: str = Field(default="미기재", description="용도지구 (없으면 '해당 없음')")
    지구단위계획구역_여부: str = Field(
        default="미기재",
        description="지구단위계획구역 지정 여부 및 구역명",
    )
    행위제한_핵심사항: str = Field(
        default="미기재",
        description="상대보호구역(학교정화구역), 절대보호구역, 가축사육제한구역 등 업종 인허가 관련 행위제한 핵심 사항 요약",
    )


class CrossCheckAssessment(BaseModel):
    건축물용도_불일치: bool = Field(
        default=False,
        description="HTML 표기 건축물용도와 건축물대장 실제 건축물용도가 실질적으로 다르면 true (예: 1종근생 vs 2종근생, 근린생활시설 vs 업무시설 등)",
    )
    건축물용도_불일치_사유: str = Field(
        default="",
        description="건축물용도 불일치 시 구체적 차이 설명 (일치 시 빈 문자열)",
    )
    사용승인일_불일치: bool = Field(
        default=False,
        description="HTML 사용승인일과 건축물대장 사용승인일의 실제 날짜(연/월/일)가 다르면 true (표기 형식 차이만 있으면 false)",
    )
    사용승인일_불일치_사유: str = Field(
        default="",
        description="사용승인일 불일치 시 구체적 차이 설명 (일치 시 빈 문자열)",
    )


class DocumentExtractionResult(BaseModel):
    html_info: HtmlListingInfo
    building_ledger: BuildingLedgerInfo
    land_use_plan: Optional[LandUsePlanInfo] = Field(
        default=None,
        description="토지이용계획확인서가 첨부된 경우에만 채우고, 미첨부 시 null",
    )
    cross_check: CrossCheckAssessment


# -----------------------------------------------------------------------------
# 3. 서류 텍스트 정제 및 파싱 유틸리티
# -----------------------------------------------------------------------------
def decode_html_bytes(file_bytes: bytes) -> str:
    """한국어 HTML 파일의 인코딩(UTF-8/CP949/EUC-KR)을 안전하게 디코딩합니다."""
    for encoding in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="replace")


def clean_invisible_chars(text: str) -> str:
    """줄바꿈 방지용 유니코드(\u2060, \u200b 등)를 제거하고 공백을 정리합니다."""
    cleaned = INVISIBLE_UNICODE_PATTERN.sub("", text)
    cleaned = cleaned.replace("\xa0", " ")
    lines = []
    for raw_line in cleaned.splitlines():
        normalized_line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if normalized_line:
            lines.append(normalized_line)
    return "\n".join(lines)


def extract_clean_html_text(file_bytes: bytes) -> str:
    """중개대상물정보 HTML에서 불필요한 태그와 숨은 유니코드 문자를 제거하고 본문을 추출합니다."""
    raw_html = decode_html_bytes(file_bytes)
    raw_html = INVISIBLE_UNICODE_PATTERN.sub("", raw_html)
    soup = BeautifulSoup(raw_html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    return clean_invisible_chars(text)


def extract_pdf_text(file_bytes: bytes) -> tuple[str, int]:
    """pypdf로 PDF 전체 페이지의 텍스트를 추출합니다."""
    reader = PdfReader(io.BytesIO(file_bytes))
    page_texts: list[str] = []

    for idx, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        cleaned = clean_invisible_chars(extracted)
        if cleaned:
            page_texts.append(f"--- [{idx}페이지] ---\n{cleaned}")

    return "\n\n".join(page_texts), len(reader.pages)


def normalize_pnu(value: str, fallback_text: str = "") -> str:
    """PNU 값에서 하이픈/공백을 제거해 19자리 숫자로 정규화합니다."""
    digits = re.sub(r"\D", "", value or "")
    if len(digits) == 19:
        return digits

    if fallback_text:
        hyphen_pattern = re.search(
            r"(\d{5}\s*[-‐‑–—]?\s*\d{5}\s*[-‐‑–—]?\s*\d\s*[-‐‑–—]?\s*\d{4}\s*[-‐‑–—]?\s*\d{4})",
            fallback_text,
        )
        if hyphen_pattern:
            candidate = re.sub(r"\D", "", hyphen_pattern.group(1))
            if len(candidate) == 19:
                return candidate

        plain_19 = re.search(r"(?<!\d)(\d{19})(?!\d)", fallback_text)
        if plain_19:
            return plain_19.group(1)

    return digits if digits else (value or "미기재")


def normalize_date_digits(value: str) -> Optional[str]:
    """날짜 문자열에서 YYYYMMDD 8자리 숫자를 추출합니다."""
    if not value or value.strip() in {"미기재", "해당 없음", "-"}:
        return None
    match = re.search(r"(\d{4})\D{0,3}(\d{1,2})\D{0,3}(\d{1,2})", value)
    if match:
        year, month, day = match.groups()
        return f"{int(year):04d}{int(month):02d}{int(day):02d}"
    digits = re.sub(r"\D", "", value)
    if len(digits) == 8:
        return digits
    return None


def is_missing_value(value: str) -> bool:
    """추출값이 비어 있거나 미기재 상태인지 판별합니다."""
    normalized = (value or "").strip()
    return normalized in {"", "미기재", "없음", "해당 없음", "-", "N/A", "null"}


def build_cross_check_warnings(
    result: DocumentExtractionResult,
    has_html_file: bool = True,
) -> list[dict[str, str]]:
    """HTML과 건축물대장 간의 핵심 항목(건축물용도, 사용승인일)을 교차 검증합니다."""
    if not has_html_file:
        return []
    warnings: list[dict[str, str]] = []

    html_use = result.html_info.표기된_건축물용도.strip()
    ledger_use = result.building_ledger.실제_건축물용도.strip()
    html_date = result.html_info.사용승인일.strip()
    ledger_date = result.building_ledger.사용승인일.strip()

    use_mismatch = result.cross_check.건축물용도_불일치
    use_reason = result.cross_check.건축물용도_불일치_사유.strip()

    if not use_mismatch and not is_missing_value(html_use) and not is_missing_value(ledger_use):
        norm_html_use = re.sub(r"\s+", "", html_use)
        norm_ledger_use = re.sub(r"\s+", "", ledger_use)
        if ("1종" in norm_html_use and "2종" in norm_ledger_use and "1종" not in norm_ledger_use) or (
            "2종" in norm_html_use and "1종" in norm_ledger_use and "2종" not in norm_ledger_use
        ):
            use_mismatch = True
            use_reason = "HTML과 건축물대장의 근린생활시설 종별(1종/2종)이 서로 다릅니다."

    if use_mismatch:
        warnings.append(
            {
                "항목": "건축물용도 불일치",
                "HTML 표기": html_use or "미기재",
                "건축물대장 실제": ledger_use or "미기재",
                "사유": use_reason or "HTML에 표기된 건축물용도와 건축물대장의 실제 용도가 다릅니다.",
            }
        )

    norm_html_date = normalize_date_digits(html_date)
    norm_ledger_date = normalize_date_digits(ledger_date)

    date_mismatch = False
    date_reason = result.cross_check.사용승인일_불일치_사유.strip()

    if norm_html_date and norm_ledger_date:
        if norm_html_date != norm_ledger_date:
            date_mismatch = True
            if not date_reason:
                date_reason = (
                    f"HTML 표기일({html_date})과 건축물대장 실제 승인일({ledger_date})이 일치하지 않습니다."
                )
    elif result.cross_check.사용승인일_불일치 and not (
        is_missing_value(html_date) and is_missing_value(ledger_date)
    ):
        date_mismatch = True

    if date_mismatch:
        warnings.append(
            {
                "항목": "사용승인일 불일치",
                "HTML 표기": html_date or "미기재",
                "건축물대장 실제": ledger_date or "미기재",
                "사유": date_reason or "HTML 사용승인일과 건축물대장 사용승인일이 다릅니다.",
            }
        )

    return warnings


# -----------------------------------------------------------------------------
# 4. Gemini 구조화 추출 호출 (google-genai + Pydantic)
# -----------------------------------------------------------------------------
def extract_structured_data_with_gemini(
    api_key: str,
    html_text: str,
    building_pdf_text: str,
    land_pdf_text: Optional[str],
    field_memo: str,
) -> DocumentExtractionResult:
    """Gemini와 Pydantic 스키마를 사용해 서류 및 텍스트 메모에서 구조화 데이터를 추출합니다."""
    client = genai.Client(api_key=api_key)
    has_html = bool((html_text or "").strip())

    system_instruction = (
        "당신은 대한민국 상업용 부동산(상가) 전문 공인중개사 보조 AI입니다. "
        "제공된 (선택) 중개대상물정보 HTML/TXT 본문, 건축물대장 PDF 본문, (선택) 토지이용계획확인서 PDF 본문, "
        "그리고 하단 텍스트 입력창(매물 조건·현장 메모·점주 인터뷰)에서 사실에 근거한 정확한 정보만 JSON 스키마에 맞춰 추출하세요.\n"
        "- 문서나 텍스트에 없는 정보는 추측하지 말고 '미기재'로 표기하세요.\n"
        "- 중개대상물정보 HTML이 미첨부된 경우, [4. 현장 메모 및 매물 조건 텍스트]와 [2. 건축물대장 PDF]에서 "
        "소재지, 전용면적(㎡), 계약면적(㎡), 해당층/총층, 보증금, 월세, 관리비, 권리금, 주차대수, 건축물용도, 사용승인일을 "
        "최대한 정확히 추출해 html_info 필드에 채워 넣으세요.\n"
        "- 건축물대장의 19자리 고유번호(PNU)는 하이픈(-)과 공백을 모두 제거한 숫자 19자리로 추출하세요.\n"
        "- 토지이용계획확인서가 미첨부된 경우 land_use_plan은 반드시 null로 반환하세요.\n"
        "- cross_check는 중개대상물정보 HTML이 첨부된 경우에만 HTML의 '표기된_건축물용도' 및 '사용승인일'을 "
        "건축물대장의 실제 내용과 대조해 실질적 불일치가 있으면 true와 사유를 작성하세요. "
        "HTML이 미첨부된 경우 건축물용도_불일치와 사용승인일_불일치는 반드시 false로 반환하세요. "
        "(날짜 표기 형식 차이 예: 2010.05.01 vs 2010-05-01은 일치로 판단합니다.)"
    )

    html_section = (
        html_text
        if has_html
        else "(미첨부 — 아래 [4. 현장 메모 및 매물 조건 텍스트]와 [2. 건축물대장 PDF]에서 매물 조건·임대정보를 추출해 html_info에 채워 넣으세요. cross_check 불일치 항목은 모두 false로 반환하세요.)"
    )
    land_section = (
        land_pdf_text
        if land_pdf_text
        else "(미첨부 — land_use_plan 필드는 반드시 null로 반환하세요.)"
    )
    memo_section = field_memo.strip() if field_memo.strip() else "(입력 없음)"

    prompt = (
        "아래 상가 서류 원문 및 매물 조건 텍스트를 분석하여 지정된 JSON 스키마로 추출하고 교차 검증 결과를 작성해 주세요.\n\n"
        "==================== [1. 중개대상물정보 HTML/TXT 원문] ====================\n"
        f"{html_section}\n\n"
        "==================== [2. 건축물대장 PDF 원문] ====================\n"
        f"{building_pdf_text}\n\n"
        "==================== [3. 토지이용계획확인서 PDF 원문] ====================\n"
        f"{land_section}\n\n"
        "==================== [4. 현장 메모 · 매물 조건 · 점주 인터뷰 텍스트] ====================\n"
        f"{memo_section}\n"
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
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=DocumentExtractionResult,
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

    parsed: Optional[DocumentExtractionResult] = None
    if getattr(response, "parsed", None) is not None:
        if isinstance(response.parsed, DocumentExtractionResult):
            parsed = response.parsed
        else:
            parsed = DocumentExtractionResult.model_validate(response.parsed)

    if parsed is None:
        if not response.text:
            raise ValueError("Gemini API로부터 유효한 JSON 응답을 받지 못했습니다.")
        parsed = DocumentExtractionResult.model_validate_json(response.text)

    parsed.building_ledger.고유번호_PNU = normalize_pnu(
        parsed.building_ledger.고유번호_PNU,
        fallback_text=building_pdf_text,
    )

    if not land_pdf_text:
        parsed.land_use_plan = None

    return parsed


# -----------------------------------------------------------------------------
# 5. 표시용 DataFrame 변환 및 결과 렌더링 헬퍼
# -----------------------------------------------------------------------------
def make_kv_dataframe(rows: list[tuple[str, str]]) -> pd.DataFrame:
    """항목/추출값 2열 DataFrame을 생성합니다."""
    return pd.DataFrame(rows, columns=["항목", "추출 내용"])


def render_extraction_tables(
    parsed_dict: dict[str, Any],
    has_land_pdf: bool,
    stage2_result: Optional[dict[str, Any]] = None,
) -> None:
    """1단계 서류 추출 결과와 (PDF 미첨부 시) PNU 자동조회 토지이용계획을 표로 표시합니다."""
    html_info = parsed_dict["html_info"]
    ledger = parsed_dict["building_ledger"]
    land_pdf = parsed_dict.get("land_use_plan")
    land_auto = (stage2_result or {}).get("land_use_auto")

    effective_land = land_pdf if (has_land_pdf and land_pdf) else (
        land_auto.get("land_use_plan") if (land_auto and land_auto.get("success")) else None
    )

    # 핵심 요약 지표 카드
    pnu_value = ledger.get("고유번호_PNU", "미기재")
    pnu_delta = "19자리 정상" if len(re.sub(r"\D", "", pnu_value)) == 19 else "자릿수 확인 필요"

    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        st.metric("19자리 고유번호 (PNU)", pnu_value, delta=pnu_delta, border=True)
    with kpi_cols[1]:
        st.metric("전용면적(㎡)", html_info.get("전용면적", "미기재"), border=True)
    with kpi_cols[2]:
        rent_summary = f"{html_info.get('보증금', '미기재')} / {html_info.get('월세', '미기재')}"
        st.metric("보증금 / 월세", rent_summary, border=True)
    with kpi_cols[3]:
        if effective_land:
            zoning_delta = "PDF 추출" if has_land_pdf else "PNU API 자동조회"
            st.metric(
                "용도지역",
                effective_land.get("용도지역", "미기재"),
                delta=zoning_delta,
                border=True,
            )
        else:
            st.metric("용도지역", "조회 실패 / 미첨부", border=True)

    st.subheader("📋 1단계. 서류 추출 및 교차 검증 결과")
    tab_html, tab_ledger, tab_land = st.tabs(
        [
            "1. 매물 조건·임대정보 (HTML / 텍스트)",
            "2. 건축물대장 (PDF)",
            "3. 토지이용계획 (PDF / PNU 자동조회)",
        ]
    )

    with tab_html:
        html_df = make_kv_dataframe(
            [
                ("소재지", html_info.get("소재지", "미기재")),
                ("전용면적(㎡)", html_info.get("전용면적", "미기재")),
                ("계약면적(㎡)", html_info.get("계약면적", "미기재")),
                ("해당층/총층", html_info.get("해당층_총층", "미기재")),
                ("보증금", html_info.get("보증금", "미기재")),
                ("월세", html_info.get("월세", "미기재")),
                ("관리비", html_info.get("관리비", "미기재")),
                ("권리금", html_info.get("권리금", "미기재")),
                ("주차대수", html_info.get("주차대수", "미기재")),
                ("표기된 건축물용도", html_info.get("표기된_건축물용도", "미기재")),
                ("사용승인일", html_info.get("사용승인일", "미기재")),
            ]
        )
        st.dataframe(
            html_df,
            hide_index=True,
            width="stretch",
            alt="중개대상물정보 HTML 추출 결과 표",
        )

    with tab_ledger:
        ledger_df = make_kv_dataframe(
            [
                ("정확한 지번 주소 (시/구/동/번지)", ledger.get("지번주소", "미기재")),
                ("도로명주소", ledger.get("도로명주소", "미기재")),
                ("19자리 고유번호 (PNU)", pnu_value),
                ("실제 건축물 용도 (층별·호별 요약)", ledger.get("실제_건축물용도", "미기재")),
                ("사용승인일", ledger.get("사용승인일", "미기재")),
                ("주구조", ledger.get("주구조", "미기재")),
            ]
        )
        st.dataframe(
            ledger_df,
            hide_index=True,
            width="stretch",
            alt="건축물대장 PDF 추출 결과 표",
        )
        if len(re.sub(r"\D", "", pnu_value)) != 19:
            st.warning(
                "추출된 고유번호(PNU)가 19자리 숫자가 아닙니다. 건축물대장 원문을 확인해 주세요."
            )

    with tab_land:
        if has_land_pdf and land_pdf:
            st.badge("첨부 PDF 추출 결과", color="blue")
            land_df = make_kv_dataframe(
                [
                    ("용도지역", land_pdf.get("용도지역", "미기재")),
                    ("용도지구", land_pdf.get("용도지구", "미기재")),
                    ("지구단위계획구역 여부", land_pdf.get("지구단위계획구역_여부", "미기재")),
                    (
                        "상대보호구역(학교정화구역) 등 행위제한 핵심 사항",
                        land_pdf.get("행위제한_핵심사항", "미기재"),
                    ),
                ]
            )
            st.dataframe(
                land_df,
                hide_index=True,
                width="stretch",
                alt="토지이용계획확인서 PDF 추출 결과 표",
            )
        elif land_auto and land_auto.get("success") and land_auto.get("land_use_plan"):
            auto_plan = land_auto["land_use_plan"]
            st.badge(f"PNU API 자동 조회 ({land_auto.get('source_label', '')})", color="green")
            if land_auto.get("notice"):
                st.info(land_auto["notice"])
            land_df = make_kv_dataframe(
                [
                    ("조회 PNU (19자리)", land_auto.get("query_pnu", pnu_value)),
                    ("용도지역", auto_plan.get("용도지역", "미기재")),
                    ("용도지구", auto_plan.get("용도지구", "미기재")),
                    ("지구단위계획구역 여부", auto_plan.get("지구단위계획구역_여부", "미기재")),
                    (
                        "상대보호구역(학교정화구역) 등 행위제한 핵심 사항",
                        auto_plan.get("행위제한_핵심사항", "미기재"),
                    ),
                ]
            )
            st.dataframe(
                land_df,
                hide_index=True,
                width="stretch",
                alt="PNU 기반 토지이용계획 API 자동 조회 결과 표",
            )
        elif land_auto:
            st.warning(land_auto.get("notice") or "PNU 기반 토지이용계획 자동 조회에 실패했습니다.")
        else:
            st.info(
                f"토지이용계획확인서가 첨부되지 않았습니다. "
                f"고유번호(PNU: `{pnu_value}`)로 자동 조회를 수행합니다."
            )


def render_stage2_results(stage2_result: dict[str, Any]) -> None:
    """2단계 외부 API 연동 결과(좌표/지도, 핵심 집객시설, 반경별 업종 점포 수 비교표)를 표시합니다."""
    st.divider()
    st.subheader("🗺️ 2단계. 입지·상권 외부 API 분석 결과")

    geocode = stage2_result.get("geocode") or {}
    facilities = stage2_result.get("facilities") or {}
    stores = stage2_result.get("commercial_stores") or {}

    # 1) 좌표 변환 및 위치 지도
    with st.container(border=True):
        st.markdown("#### 1) 카카오 로컬 주소 → 좌표 변환 결과")
        if geocode.get("success"):
            c1, c2 = st.columns([1.2, 1.8])
            with c1:
                coord_df = make_kv_dataframe(
                    [
                        ("검색에 사용된 주소", str(geocode.get("query_used", ""))),
                        ("매칭 주소", str(geocode.get("matched_address", ""))),
                        ("지번 주소", str(geocode.get("jibun_address", "") or "-")),
                        ("도로명 주소", str(geocode.get("road_address", "") or "-")),
                        ("위도 (y)", f"{geocode['y']:.6f}"),
                        ("경도 (x)", f"{geocode['x']:.6f}"),
                    ]
                )
                st.dataframe(
                    coord_df,
                    hide_index=True,
                    width="stretch",
                    alt="카카오 로컬 주소 좌표 변환 결과 표",
                )
            with c2:
                map_df = pd.DataFrame(
                    [{"lat": float(geocode["y"]), "lon": float(geocode["x"])}]
                )
                st.map(map_df, zoom=15, height=250, alt="매물 위치 지도")
        else:
            st.warning(
                f"카카오 주소 좌표 변환에 실패했습니다: {geocode.get('error', '원인 미상')}"
            )

    # 2) 반경 300m / 500m 핵심 집객시설 (카카오 카테고리 API)
    with st.container(border=True):
        st.markdown("#### 2) 반경 300m · 500m 핵심 집객시설 (카카오 로컬 API)")
        fac_rows = facilities.get("rows") or []
        if fac_rows:
            fac_df = pd.DataFrame(fac_rows)
            st.dataframe(
                fac_df,
                hide_index=True,
                width="stretch",
                alt="반경 300m 및 500m 핵심 집객시설 현황표",
            )
            schools_200 = facilities.get("schools_within_200m") or []
            if schools_200:
                st.warning(
                    f"🏫 **학교 반경 200m 이내 감지**: {', '.join(schools_200)} — "
                    "교육환경보호법상 상대보호구역(학교정화구역) 해당 여부를 반드시 확인하세요."
                )
        else:
            st.warning(
                f"핵심 집객시설 조회 결과가 없습니다: {facilities.get('error', '')}"
            )

    # 3) 반경 300m / 500m / 1,000m 업종별 점포 수 비교표
    with st.container(border=True):
        st.markdown("#### 3) 반경별 업종 점포 수 비교 (300m · 500m · 1,000m)")
        source = stores.get("source")
        source_label = stores.get("source_label", "")

        if source == "public_data":
            st.badge(source_label, color="green")
            totals = stores.get("radius_totals") or {}
            if totals:
                st.caption(
                    f"소상공인시장진흥공단 전체 영업 점포 수 기준 — "
                    f"300m: {totals.get(300, 0):,}개 · "
                    f"500m: {totals.get(500, 0):,}개 · "
                    f"1,000m: {totals.get(1000, 0):,}개"
                )
        elif source == "kakao_fallback":
            st.badge(source_label, color="orange")
            st.info(
                "공공데이터포털 상가(상권)정보 API 호출에 일시적 제한 또는 오류가 발생하여 "
                "카카오 로컬 API(FD6 음식점·CE7 카페·카테고리/키워드) 기반 반경 집계로 자동 대체되었습니다.\n\n"
                f"- 대체 사유: `{stores.get('fallback_reason', '')}`"
            )
            overview = stores.get("kakao_overview") or {}
            if overview:
                ov_cols = st.columns(3)
                for idx, r in enumerate((300, 500, 1000)):
                    ov = overview.get(r, {})
                    with ov_cols[idx]:
                        st.metric(
                            f"반경 {r:,}m 음식점(FD6) / 카페(CE7)",
                            f"{ov.get('음식점 전체(FD6)', 0):,} / {ov.get('카페(CE7)', 0):,}",
                            border=True,
                        )

        store_rows = stores.get("rows") or []
        if store_rows:
            store_df = pd.DataFrame(
                store_rows,
                columns=["업종", "반경 300m", "반경 500m", "반경 1,000m"],
            )
            st.dataframe(
                store_df,
                hide_index=True,
                width="stretch",
                alt="반경 300m, 500m, 1000m 업종별 점포 수 비교표",
            )
        else:
            st.warning(
                f"업종별 점포 수 집계 결과가 없습니다: {stores.get('error') or stores.get('fallback_reason', '')}"
            )

    # 4) 4단계 확장: 정밀 배후·교통·인구 입지 분석 (500m 주거 세대수 · 버스정류장 · 행정동 인구)
    backdrop = stage2_result.get("precision_backdrop") or {}
    if backdrop:
        res_500 = backdrop.get("residential_500m") or {}
        bus_info = backdrop.get("bus_stops") or {}
        pop_info = backdrop.get("population") or {}
        region_info = backdrop.get("region") or {}

        with st.container(border=True):
            st.markdown("#### 4) 정밀 배후·교통·인구 입지 분석 (4단계 확장)")

            b_cols = st.columns(4)
            with b_cols[0]:
                st.metric(
                    "반경 500m 아파트·오피스텔",
                    f"{int(res_500.get('complex_count', 0)):,}개 단지",
                    delta=f"실측 {int(res_500.get('verified_complex_count', 0))}개 단지",
                    border=True,
                )
            with b_cols[1]:
                tot_units = int(res_500.get("total_residential_units", 0))
                hhld_cnt = int(res_500.get("total_households", 0))
                off_cnt = int(res_500.get("total_officetel_units", 0))
                st.metric(
                    "500m 실측 배후 세대·호수",
                    f"{tot_units:,}세대·호",
                    delta=f"공동주택 {hhld_cnt:,} / 오피스텔 {off_cnt:,}",
                    border=True,
                )
            with b_cols[2]:
                if bus_info.get("success"):
                    st.metric(
                        "버스정류장 (300m / 500m)",
                        f"{bus_info.get('count_300m', 0)}개 / {bus_info.get('count_500m', 0)}개",
                        delta="TAGO 실측",
                        border=True,
                    )
                else:
                    hub_cnt = len(bus_info.get("major_names") or [])
                    st.metric(
                        "버스정류장 (TAGO)",
                        f"교통거점 {hub_cnt}곳" if hub_cnt else "API 활용신청 대기",
                        border=True,
                    )
            with b_cols[3]:
                if pop_info.get("success") and pop_info.get("stats"):
                    ps = pop_info["stats"]
                    st.metric(
                        f"{region_info.get('dong') or '행정동'} 총 인구수",
                        f"{int(ps.get('총_인구수', 0)):,}명",
                        delta=f"{int(ps.get('총_세대수', 0)):,}세대",
                        border=True,
                    )
                else:
                    est_res = int(round(tot_units * 2.1)) if tot_units > 0 else 0
                    st.metric(
                        f"{region_info.get('dong') or '행정동'} 배후 추정인구",
                        f"약 {est_res:,}명" if est_res else "API 활용신청 대기",
                        delta="500m 실측 세대 기반" if est_res else None,
                        border=True,
                    )

            tab_res, tab_bus, tab_pop = st.tabs(
                [
                    "🏘️ 반경 500m 아파트·주거 배후 세대수",
                    "🚌 반경 300m·500m 버스정류장",
                    "👥 행정동 인구통계",
                ]
            )

            with tab_res:
                st.badge(res_500.get("source_label", "배후 주거 분석"), color="green")
                res_rows = res_500.get("rows") or []
                if res_rows:
                    res_df = pd.DataFrame(res_rows)
                    st.dataframe(
                        res_df,
                        hide_index=True,
                        width="stretch",
                        alt="반경 500m 아파트 및 오피스텔 배후 세대수 표",
                    )
                else:
                    st.info("반경 500m 내에서 확인된 아파트·오피스텔 단지가 없습니다.")

            with tab_bus:
                if bus_info.get("success"):
                    st.badge(bus_info.get("source_label", "TAGO 버스정류소"), color="green")
                    st.caption(
                        f"반경 300m 내 {bus_info.get('count_300m', 0)}개소 · "
                        f"반경 500m 내 {bus_info.get('count_500m', 0)}개소"
                    )
                    bus_rows = bus_info.get("rows") or []
                    if bus_rows:
                        st.dataframe(
                            pd.DataFrame(bus_rows),
                            hide_index=True,
                            width="stretch",
                            alt="반경 500m 이내 버스정류장 목록 표",
                        )
                else:
                    st.badge("TAGO API 활용신청 대기", color="orange")
                    if bus_info.get("major_names"):
                        st.write("인근 확인된 주요 버스·환승 거점: " + ", ".join(bus_info["major_names"]))
                    st.info(bus_info.get("notice") or "국토교통부 TAGO 버스정류소 API 활용신청이 필요합니다.")

            with tab_pop:
                if pop_info.get("success") and pop_info.get("stats"):
                    ps = pop_info["stats"]
                    st.badge(pop_info.get("source_label", "행정안전부 인구 API"), color="green")
                    pop_df = make_kv_dataframe(
                        [
                            ("기준년월", str(ps.get("기준년월", "-"))),
                            ("행정동명 (코드)", f"{ps.get('행정동명', '-')} ({ps.get('행정동코드', '-')})"),
                            ("총 인구수", f"{int(ps.get('총_인구수', 0)):,}명"),
                            ("총 세대수", f"{int(ps.get('총_세대수', 0)):,}세대"),
                            ("세대당 평균 인구", f"{ps.get('세대당_인구', 0)}명"),
                            ("남녀 인구 구성", f"남 {int(ps.get('남자_인구수', 0)):,}명 / 여 {int(ps.get('여자_인구수', 0)):,}명 ({ps.get('남녀_비율', '')})"),
                        ]
                    )
                    st.dataframe(
                        pop_df,
                        hide_index=True,
                        width="stretch",
                        alt="행정동 주민등록 인구 및 세대현황 표",
                    )
                else:
                    st.badge("행정안전부 인구 API 활용신청 대기", color="orange")
                    if region_info.get("h_name"):
                        st.caption(
                            f"식별된 행정동: `{region_info.get('h_name')}` (행정동코드 `{region_info.get('h_code')}`)"
                        )
                    st.info(pop_info.get("notice") or "행정안전부 주민등록 인구 API 활용신청이 필요합니다.")


def _safe_filename_slug(text: str) -> str:
    """다운로드 파일명용 안전한 문자열을 생성합니다."""
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", (text or "").strip())
    return cleaned[:40] if cleaned else "상가매물"


def render_stage3_results(
    parsed_result: dict[str, Any],
    cross_check_warnings: list[dict[str, str]],
    stage2_result: Optional[dict[str, Any]],
    report: Optional[dict[str, Any]],
    blog_html: str,
    sangga_ad_text: str,
    daangn_text: str,
    stage3_error: str,
    field_memo: str,
    current_gemini_key: str,
) -> None:
    """3단계 AI 종합 상권 분석 리포트, 당근 900자 요약, 네이버 블로그용 HTML, gemini-sangga-ad 요약 텍스트를 표시합니다."""
    st.divider()

    hdr_col1, hdr_col2 = st.columns([3.2, 1.0])
    with hdr_col1:
        st.subheader("🧠 3단계. 황금터잡이 신소장 AI 종합 상권·업종 분석 리포트")
    with hdr_col2:
        if st.button("🔄 3단계 리포트 재생성", width="stretch", key="regen_stage3_btn"):
            if not current_gemini_key:
                st.warning("GEMINI_API_KEY가 설정되어 있지 않아 리포트를 생성할 수 없습니다.")
            else:
                with st.spinner(f"Gemini ({GEMINI_MODEL_NAME})로 3단계 리포트를 다시 생성 중입니다..."):
                    try:
                        new_report = generate_stage3_ai_report(
                            api_key=current_gemini_key,
                            parsed_result=parsed_result,
                            cross_check_warnings=cross_check_warnings,
                            stage2_result=stage2_result,
                            field_memo=field_memo,
                        )
                        new_html = build_naver_blog_html(
                            parsed_result=parsed_result,
                            cross_check_warnings=cross_check_warnings,
                            stage2_result=stage2_result,
                            report=new_report,
                        )
                        new_ad_text = build_sangga_ad_summary_text(
                            parsed_result=parsed_result,
                            cross_check_warnings=cross_check_warnings,
                            stage2_result=stage2_result,
                            report=new_report,
                            field_memo=field_memo,
                        )
                        new_daangn_text = build_daangn_summary_text(
                            parsed_result=parsed_result,
                            stage2_result=stage2_result,
                            report=new_report,
                            field_memo=field_memo,
                        )
                        st.session_state["stage3_report"] = new_report
                        st.session_state["blog_html"] = new_html
                        st.session_state["sangga_ad_text"] = new_ad_text
                        st.session_state["daangn_text"] = new_daangn_text
                        st.session_state["stage3_error"] = ""
                        st.rerun()
                    except Exception as exc:
                        st.session_state["stage3_error"] = str(exc)
                        st.rerun()

    if stage3_error:
        st.error(f"3단계 AI 종합 리포트 생성 중 오류가 발생했습니다: {stage3_error}")
        return

    if not report:
        st.info("3단계 AI 리포트가 아직 생성되지 않았습니다. 상단의 '3단계 리포트 재생성' 버튼을 눌러주세요.")
        return

    # AI 분석 핵심 결과 카드
    with st.container(border=True):
        st.badge(f"핵심 상권 유형: {report.get('핵심_상권_유형', '-')}", color="blue")
        st.markdown("#### ① 입지 및 상권 진단 (3줄 요약)")
        for idx, line in enumerate(report.get("입지_상권_진단_3줄", []), start=1):
            st.markdown(f"**{idx}.** {line}")

        gap_col, syn_col = st.columns(2)
        with gap_col:
            with st.container(border=True):
                st.markdown("#### ②-1. 수요-공급 갭(Gap) 분석")
                st.write(report.get("수요_공급_갭_분석", ""))
        with syn_col:
            with st.container(border=True):
                st.markdown("#### ②-2. 1·2차 업종 동선 시너지 분석")
                st.write(report.get("업종_동선_시너지_분석", ""))

        st.markdown("#### ③ 법적·물리적 필터링 통과 추천 업종 TOP 3")
        top3 = report.get("추천_업종_TOP3", [])
        if top3:
            top3_cols = st.columns(len(top3))
            for col, biz in zip(top3_cols, top3):
                with col:
                    with st.container(border=True):
                        st.badge(f"TOP {biz.get('순위', '')}", color="orange")
                        st.markdown(f"##### {biz.get('업종명', '')}")
                        st.markdown(f"**추천 사유:** {biz.get('추천_사유', '')}")
                        st.markdown(f"**인허가 적합성:** {biz.get('인허가_적합성', '')}")
                        st.markdown(f"**면적(㎡)·수익성:** {biz.get('수익성_및_면적_적합성', '')}")
                        st.markdown(f"**필수 시설 체크:** {biz.get('필수_시설_체크포인트', '')}")

        if report.get("리스크_체크사항"):
            st.warning(
                "⚠️ **계약 전 실무 리스크 체크포인트**\n"
                + "\n".join(f"- {item}" for item in report["리스크_체크사항"])
            )

        st.info(f"💼 **황금터잡이 신소장 핵심 총평**\n\n{report.get('신소장_총평', '')}")

    ledger = parsed_result.get("building_ledger", {})
    loc_slug = _safe_filename_slug(
        ledger.get("지번주소") or parsed_result.get("html_info", {}).get("소재지", "")
    )
    today_str = datetime.now().strftime("%Y%m%d")

    # 출력물 (당근 900자 요약 / 블로그 HTML / 스킬 요약)을 한눈에 고를 수 있는 탭 구성
    if not daangn_text:
        daangn_text = build_daangn_summary_text(
            parsed_result=parsed_result,
            stage2_result=stage2_result,
            report=report,
            field_memo=field_memo,
        )

    with st.container(border=True):
        st.markdown("#### 📦 최종 출력물 선택 (당근 900자 요약 · 네이버 블로그 HTML · 스킬 입력용)")
        out_tab_daangn, out_tab_blog, out_tab_skill = st.tabs(
            [
                "🥕 당근마켓용 핵심 요약 (900자 내외)",
                "🌐 네이버 블로그용 HTML 분석표",
                "📋 gemini-sangga-ad 3·4단계 입력용",
            ]
        )

        with out_tab_daangn:
            char_total = len(daangn_text)
            char_nospace = len(re.sub(r"\s+", "", daangn_text))
            st.badge(
                f"공백 포함 {char_total:,}자 / 공백 제외 {char_nospace:,}자 (당근 권장 900자 내외)",
                color="orange",
            )
            st.caption(
                "핵심 매물 조건·입지 팩트·추천 업종 TOP 3만 900자 내외로 압축했습니다. "
                "우측 상단 복사 아이콘을 눌러 당근마켓에 바로 붙여넣으세요."
            )
            st.code(daangn_text, language="text")
            st.download_button(
                label="🥕 당근마켓용 핵심 요약 다운로드 (.txt)",
                data=daangn_text.encode("utf-8"),
                file_name=f"당근요약_{loc_slug}_{today_str}.txt",
                mime="text/plain",
                type="primary",
                width="stretch",
            )

        with out_tab_blog:
            st.caption(
                "아래 파란색 버튼을 클릭한 뒤 네이버 블로그 스마트에디터에 Ctrl+V로 붙여넣거나, "
                "완성된 HTML 파일을 다운로드해 사용하세요."
            )
            st.download_button(
                label="💾 네이버 블로그용 상권분석표 HTML 다운로드 (.html)",
                data=blog_html.encode("utf-8"),
                file_name=f"상권분석표_{loc_slug}_{today_str}.html",
                mime="text/html",
                type="primary",
                width="stretch",
            )
            components.html(blog_html, height=1180, scrolling=True)

        with out_tab_skill:
            st.caption(
                "코드 박스 우측 상단의 복사 버튼을 눌러 `gemini-sangga-ad` 스킬의 "
                "3단계(상권분석 데이터)·4단계(신소장 인사이트)에 그대로 붙여넣으세요."
            )
            st.code(sangga_ad_text, language="markdown")
            st.download_button(
                label="📄 gemini-sangga-ad 3·4단계 요약 텍스트 다운로드 (.txt)",
                data=sangga_ad_text.encode("utf-8"),
                file_name=f"sangga_ad_3_4단계_{loc_slug}_{today_str}.txt",
                mime="text/plain",
                width="stretch",
            )


def render_raw_text_preview(raw_data: dict[str, Any], expanded: bool = False) -> None:
    """정제된 서류 원문 텍스트 미리보기를 표시합니다."""
    with st.expander("📄 추출된 원문 텍스트 미리보기 (HTML 정제본 / PDF 추출본)", expanded=expanded):
        preview_tabs = st.tabs(
            [
                f"중개대상물 HTML/TXT ({len(raw_data.get('html_text') or ''):,}자)",
                f"건축물대장 PDF ({raw_data['building_pages']}p / {len(raw_data['building_pdf_text']):,}자)",
                "토지이용계획확인서 PDF",
            ]
        )
        with preview_tabs[0]:
            if raw_data.get("html_text"):
                st.text_area(
                    "중개대상물정보 HTML/TXT 정제 본문",
                    value=raw_data["html_text"],
                    height=300,
                    disabled=True,
                    key="preview_html_text_area",
                )
            else:
                st.caption(
                    "중개대상물정보 파일이 첨부되지 않았습니다. 아래 텍스트 입력 내용과 건축물대장 PDF를 기준으로 분석했습니다."
                )
        with preview_tabs[1]:
            st.text_area(
                "건축물대장 PDF 추출 본문",
                value=raw_data["building_pdf_text"],
                height=300,
                disabled=True,
                key="preview_building_pdf_area",
            )
        with preview_tabs[2]:
            if raw_data.get("land_pdf_text"):
                st.text_area(
                    "토지이용계획확인서 PDF 추출 본문",
                    value=raw_data["land_pdf_text"],
                    height=300,
                    disabled=True,
                    key="preview_land_pdf_area",
                )
            else:
                st.caption("토지이용계획확인서 PDF가 첨부되지 않았습니다.")


# -----------------------------------------------------------------------------
# 6. 인증 게이트 및 사이드바 렌더링
# -----------------------------------------------------------------------------
init_session_state()

app_password = get_secret("APP_PASSWORD", "")
gemini_api_key = get_secret("GEMINI_API_KEY", "")
kakao_api_key = get_secret("KAKAO_REST_API_KEY", "")
data_go_kr_key = get_secret("DATA_GO_KR_API_KEY", "")
vworld_api_key = get_secret("VWORLD_API_KEY", "")

with st.sidebar:
    st.header("🔐 사무소 인증 및 상태")

    if not st.session_state["authenticated"]:
        if not app_password:
            st.error(
                "APP_PASSWORD가 설정되지 않았습니다. `.env` 또는 Streamlit Secrets에 `APP_PASSWORD`를 등록해 주세요."
            )
        else:
            with st.form("sidebar_login_form", clear_on_submit=True):
                pw_input = st.text_input(
                    "사무소 비밀번호",
                    type="password",
                    placeholder="비밀번호를 입력하세요",
                )
                login_submitted = st.form_submit_button(
                    "로그인",
                    type="primary",
                    width="stretch",
                )
                if login_submitted:
                    if hmac.compare_digest(pw_input.strip(), app_password):
                        st.session_state["authenticated"] = True
                        st.session_state["auth_error"] = ""
                        st.rerun()
                    else:
                        st.session_state["auth_error"] = "비밀번호가 올바르지 않습니다."

            if st.session_state["auth_error"]:
                st.error(st.session_state["auth_error"])
    else:
        st.success("사무소 인증 완료")
        st.caption("현재 브라우저 세션은 다른 접속자와 완전히 독립되어 관리됩니다.")

        st.divider()
        st.subheader("API 연동 상태 (1·2·3단계)")
        if gemini_api_key:
            st.badge("GEMINI_API_KEY 연결됨", color="green")
        else:
            st.badge("GEMINI_API_KEY 미입력", color="orange")

        if kakao_api_key:
            st.badge("KAKAO_REST_API_KEY 연결됨", color="green")
        else:
            st.badge("KAKAO_REST_API_KEY 미입력", color="orange")

        if data_go_kr_key:
            st.badge("DATA_GO_KR_API_KEY 연결됨", color="green")
        else:
            st.badge("DATA_GO_KR_API_KEY 미입력", color="orange")

        st.divider()
        if st.button("🔄 새 물건 분석 (세션 초기화)", width="stretch"):
            reset_analysis_state()
            st.rerun()

        if st.button("🚪 로그아웃", width="stretch"):
            reset_analysis_state()
            st.session_state["authenticated"] = False
            st.rerun()


# -----------------------------------------------------------------------------
# 7. 메인 화면 (인증 전 비공개)
# -----------------------------------------------------------------------------
st.title("🏢 참좋은부동산 상가 상권·업종 통합분석기")

if not st.session_state["authenticated"]:
    if not app_password:
        st.error(
            "보안을 위해 `APP_PASSWORD`가 설정되지 않은 상태에서는 앱을 열 수 없습니다. "
            "Streamlit Cloud의 **Settings → Secrets** (또는 로컬 `.env`)에 `APP_PASSWORD`를 입력해 주세요."
        )
        st.stop()
    st.info(
        "참좋은부동산 소속공인중개사 전용 도구입니다. "
        "왼쪽 사이드바 또는 아래 로그인 창에서 사무소 비밀번호를 입력해 주세요."
    )
    with st.container(border=True):
        with st.form("main_login_form", clear_on_submit=True):
            main_pw = st.text_input(
                "사무소 비밀번호 입력",
                type="password",
                placeholder="사무소 공용 비밀번호를 입력하세요",
            )
            main_login_submitted = st.form_submit_button(
                "🔐 인증하고 분석기 열기",
                type="primary",
            )
            if main_login_submitted:
                if hmac.compare_digest(main_pw.strip(), app_password):
                    st.session_state["authenticated"] = True
                    st.session_state["auth_error"] = ""
                    st.rerun()
                else:
                    st.session_state["auth_error"] = "비밀번호가 올바르지 않습니다."
        if st.session_state["auth_error"]:
            st.error(st.session_state["auth_error"])
    st.stop()

st.caption(
    "1단계 서류 추출·검증 → 2·4단계 상권·500m 주거세대수·교통·인구 API → 3단계 신소장 AI 리포트·블로그 HTML 원클릭 생성"
)

# 교차 검증 경고가 존재할 경우 화면 최상단에 빨간색 st.error 박스로 명확히 표시
if st.session_state["cross_check_warnings"]:
    warning_lines = ["🚨 **서류 교차 검증 불일치 경고 (중개대상물 HTML vs 건축물대장 실제 내용)**"]
    for warn in st.session_state["cross_check_warnings"]:
        warning_lines.append(
            f"- **{warn['항목']}** | HTML 표기: `{warn['HTML 표기']}` ↔ 건축물대장 실제: `{warn['건축물대장 실제']}`\n"
            f"  - 상세 사유: {warn['사유']}"
        )
    st.error("\n".join(warning_lines))

# -----------------------------------------------------------------------------
# 8. 3종 서류 업로드 및 현장 메모 입력 UI
# -----------------------------------------------------------------------------
nonce = st.session_state["uploader_reset_nonce"]

with st.container(border=True):
    st.subheader("서류 업로드 및 현장 메모 입력")

    col1, col2, col3 = st.columns(3)
    with col1:
        html_file = st.file_uploader(
            "파일 1 (선택): 중개대상물정보 (.html / .txt)",
            type=["html", "htm", "txt"],
            key=f"upload_html_{nonce}",
            help="줄바꿈 방지 유니코드 문자(\\u2060, \\u200b)는 자동으로 정제됩니다. 미첨부 시 아래 텍스트 입력 내용을 사용합니다.",
        )
        st.caption(
            "미첨부 시 아래 텍스트 입력창과 건축물대장 PDF에서 매물 조건을 자동 추출합니다."
        )
    with col2:
        building_pdf_file = st.file_uploader(
            "파일 2 (필수): 건축물대장 표제부/전유부 PDF (.pdf)",
            type=["pdf"],
            key=f"upload_building_pdf_{nonce}",
            help="표제부와 전유부가 포함된 건축물대장 PDF 파일을 올려주세요.",
        )
    with col3:
        land_pdf_file = st.file_uploader(
            "파일 3 (선택): 토지이용계획확인서 PDF (.pdf)",
            type=["pdf"],
            key=f"upload_land_pdf_{nonce}",
        )
        st.caption(
            "미첨부 시 건축물대장의 19자리 고유번호(PNU)로 2단계 API에서 자동 조회합니다."
        )

    field_memo_input = st.text_area(
        "매물 조건 · 현장 메모 · 점주 인터뷰 내용 (HTML 미첨부 시 여기에 매물 정보를 입력하세요)",
        value=st.session_state["field_memo"],
        height=140,
        placeholder=(
            "예) 전용 49.5㎡, 1층/5층, 보증금 3,000만원 / 월세 180만원 / 관리비 15만원 / 권리금 없음, 주차 8대\n"
            "전면 폭 6m, 코너 자리, 현재 카페 운영 중(월매출 약 2,500만원), 주방 덕트 설치 가능..."
        ),
        key=f"field_memo_widget_{nonce}",
    )

    run_integrated = st.button(
        "🚀 통합 분석 실행",
        type="primary",
        width="stretch",
        help="건축물대장 PDF만 있어도 실행됩니다. 버튼 한 번으로 1~4단계 통합 분석과 블로그 HTML 생성까지 자동 실행합니다.",
    )


# -----------------------------------------------------------------------------
# 9. 원클릭 통합 분석 실행 (1단계 서류 파싱 → 2·4단계 외부 API → 3단계 AI 리포트·HTML)
# -----------------------------------------------------------------------------
if run_integrated:
    st.session_state["field_memo"] = field_memo_input

    missing_files = []
    if building_pdf_file is None:
        missing_files.append("파일 2: 건축물대장 표제부/전유부 PDF (.pdf)")

    if missing_files:
        st.warning("필수 서류가 누락되었습니다: " + ", ".join(missing_files))
    else:
        with st.status("통합 분석을 실행하고 있습니다...", expanded=True) as status_box:
            # [Step 1] 원문 텍스트 정제 및 추출
            status_box.write("1/4 단계: 서류 텍스트 정제 및 PDF 추출 중...")
            try:
                html_text = ""
                has_html_file = html_file is not None
                if html_file is not None:
                    if html_file.name.lower().endswith(".txt"):
                        html_text = clean_invisible_chars(
                            decode_html_bytes(html_file.getvalue())
                        )
                    else:
                        html_text = extract_clean_html_text(html_file.getvalue())
                building_pdf_text, building_pages = extract_pdf_text(
                    building_pdf_file.getvalue()
                )
                land_pdf_text = ""
                land_pages = 0
                if land_pdf_file is not None:
                    land_pdf_text, land_pages = extract_pdf_text(land_pdf_file.getvalue())

                st.session_state["extracted_raw"] = {
                    "html_name": html_file.name if html_file is not None else None,
                    "html_text": html_text,
                    "has_html_file": has_html_file,
                    "building_name": building_pdf_file.name,
                    "building_pdf_text": building_pdf_text,
                    "building_pages": building_pages,
                    "land_name": land_pdf_file.name if land_pdf_file is not None else None,
                    "land_pdf_text": land_pdf_text,
                    "land_pages": land_pages,
                    "has_land_pdf": land_pdf_file is not None,
                    "field_memo": field_memo_input.strip(),
                    "extracted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
            except Exception as exc:
                status_box.update(label="서류 읽기 오류", state="error")
                st.session_state["analysis_status"] = "error"
                st.session_state["analysis_message"] = f"서류 파일 읽기 중 오류가 발생했습니다: {exc}"
                st.session_state["parsed_result"] = None
                st.session_state["cross_check_warnings"] = []
                st.session_state["stage2_result"] = None
                st.session_state["stage3_report"] = None
                st.session_state["blog_html"] = ""
                st.session_state["sangga_ad_text"] = ""
                st.rerun()

            raw_now = st.session_state["extracted_raw"]
            if not raw_now["building_pdf_text"].strip():
                status_box.write("⚠️ 건축물대장 PDF에서 추출된 텍스트가 비어 있습니다 (스캔본 여부 확인 필요).")

            # GEMINI_API_KEY 미입력 시 예외 처리
            current_gemini_key = get_secret("GEMINI_API_KEY", "")
            if not current_gemini_key:
                status_box.update(label="GEMINI_API_KEY 미입력 — 원문 미리보기 모드", state="complete")
                st.session_state["parsed_result"] = None
                st.session_state["cross_check_warnings"] = []
                st.session_state["stage2_result"] = None
                st.session_state["stage3_report"] = None
                st.session_state["blog_html"] = ""
                st.session_state["sangga_ad_text"] = ""
                st.session_state["analysis_status"] = "no_api_key"
                st.session_state["analysis_message"] = (
                    "`.env` 파일(또는 Streamlit Secrets)에 `GEMINI_API_KEY`가 아직 입력되지 않았습니다. "
                    "API 키를 설정한 뒤 다시 실행하시면 1~3단계 통합 분석과 블로그 HTML 생성이 자동으로 완료됩니다. "
                    "아래에서 정제된 서류 원문 텍스트 미리보기를 먼저 확인하실 수 있습니다."
                )
                st.rerun()

            # [Step 2] 1단계: Gemini AI 구조화 추출 및 교차 검증
            status_box.write(f"2/4 단계: Gemini ({GEMINI_MODEL_NAME}) 서류 구조화 추출 및 교차 검증 중...")
            try:
                result = extract_structured_data_with_gemini(
                    api_key=current_gemini_key,
                    html_text=raw_now["html_text"],
                    building_pdf_text=raw_now["building_pdf_text"],
                    land_pdf_text=raw_now["land_pdf_text"] if raw_now["has_land_pdf"] else None,
                    field_memo=raw_now["field_memo"],
                )
                warnings = build_cross_check_warnings(
                    result,
                    has_html_file=raw_now.get("has_html_file", False),
                )
                parsed_dict = result.model_dump()
            except Exception as exc:
                status_box.update(label="1단계 AI 서류 추출 오류", state="error")
                st.session_state["parsed_result"] = None
                st.session_state["cross_check_warnings"] = []
                st.session_state["stage2_result"] = None
                st.session_state["stage3_report"] = None
                st.session_state["blog_html"] = ""
                st.session_state["sangga_ad_text"] = ""
                st.session_state["analysis_status"] = "error"
                st.session_state["analysis_message"] = (
                    f"Gemini AI 구조화 추출 중 오류가 발생했습니다: {exc}"
                )
                st.rerun()

            # [Step 3] 2·4단계: 외부 API 자동 조회 (카카오 + 공공데이터 상권 + PNU 토지이용 + 500m 주거세대수·버스·행정동 인구)
            status_box.write(
                "3/4 단계: 카카오 좌표/집객시설, 300m·500m·1,000m 상권 업종, 500m 주거 배후 세대수·교통·행정동 인구 및 PNU 토지이용 API 조회 중..."
            )
            current_kakao_key = get_secret("KAKAO_REST_API_KEY", "")
            current_data_key = get_secret("DATA_GO_KR_API_KEY", "")
            current_vworld_key = get_secret("VWORLD_API_KEY", "")

            ledger_info = parsed_dict["building_ledger"]
            html_info_dict = parsed_dict["html_info"]

            stage2_res = run_stage2_external_analysis(
                kakao_api_key=current_kakao_key,
                data_go_kr_key=current_data_key,
                jibun_address=ledger_info.get("지번주소", ""),
                road_address=ledger_info.get("도로명주소", ""),
                html_location=html_info_dict.get("소재지", ""),
                pnu_19=ledger_info.get("고유번호_PNU", ""),
                has_land_pdf=raw_now["has_land_pdf"],
                vworld_api_key=current_vworld_key,
            )

            # [Step 4] 3단계: 황금터잡이 신소장 AI 종합 리포트 + 블로그 HTML + sangga-ad 요약 생성
            status_box.write(
                f"4/4 단계: Gemini ({GEMINI_MODEL_NAME}) 황금터잡이 신소장 종합 리포트 및 네이버 블로그 HTML 생성 중..."
            )
            stage3_report_dict: Optional[dict[str, Any]] = None
            blog_html_str = ""
            sangga_ad_str = ""
            daangn_str = ""
            stage3_err = ""
            try:
                stage3_report_dict = generate_stage3_ai_report(
                    api_key=current_gemini_key,
                    parsed_result=parsed_dict,
                    cross_check_warnings=warnings,
                    stage2_result=stage2_res,
                    field_memo=raw_now["field_memo"],
                )
                blog_html_str = build_naver_blog_html(
                    parsed_result=parsed_dict,
                    cross_check_warnings=warnings,
                    stage2_result=stage2_res,
                    report=stage3_report_dict,
                )
                sangga_ad_str = build_sangga_ad_summary_text(
                    parsed_result=parsed_dict,
                    cross_check_warnings=warnings,
                    stage2_result=stage2_res,
                    report=stage3_report_dict,
                    field_memo=raw_now["field_memo"],
                )
                daangn_str = build_daangn_summary_text(
                    parsed_result=parsed_dict,
                    stage2_result=stage2_res,
                    report=stage3_report_dict,
                    field_memo=raw_now["field_memo"],
                )
            except Exception as exc:
                stage3_err = str(exc)

            st.session_state["parsed_result"] = parsed_dict
            st.session_state["cross_check_warnings"] = warnings
            st.session_state["stage2_result"] = stage2_res
            st.session_state["stage3_report"] = stage3_report_dict
            st.session_state["blog_html"] = blog_html_str
            st.session_state["sangga_ad_text"] = sangga_ad_str
            st.session_state["daangn_text"] = daangn_str
            st.session_state["stage3_error"] = stage3_err
            st.session_state["analysis_status"] = "success"
            st.session_state["analysis_message"] = (
                f"1~3단계 서류 추출·상권 API 조회·AI 리포트 및 블로그 HTML 생성이 완료되었습니다. ({raw_now['extracted_at']})"
                if not stage3_err
                else f"1~2단계 분석은 완료되었으나 3단계 AI 리포트 생성 중 오류가 발생했습니다. ({raw_now['extracted_at']})"
            )
            status_box.update(label="통합 분석 완료!", state="complete")
            st.rerun()


# -----------------------------------------------------------------------------
# 10. 추출 및 통합 분석 결과 표시 영역 (세션 상태 기반)
# -----------------------------------------------------------------------------
status = st.session_state["analysis_status"]
raw_data = st.session_state["extracted_raw"]
parsed_result = st.session_state["parsed_result"]
stage2_result = st.session_state["stage2_result"]
stage3_report = st.session_state["stage3_report"]
blog_html = st.session_state["blog_html"]
sangga_ad_text = st.session_state["sangga_ad_text"]
daangn_text = st.session_state["daangn_text"]
stage3_error = st.session_state["stage3_error"]

if status == "no_api_key" and raw_data:
    st.warning(st.session_state["analysis_message"])
    if raw_data.get("field_memo"):
        with st.container(border=True):
            st.subheader("📝 입력된 현장 메모")
            st.write(raw_data["field_memo"])
    render_raw_text_preview(raw_data, expanded=True)

elif status == "error":
    st.error(st.session_state["analysis_message"])
    if raw_data:
        render_raw_text_preview(raw_data, expanded=True)

elif status == "success" and parsed_result and raw_data:
    st.success(st.session_state["analysis_message"])

    if not raw_data.get("has_html_file", True):
        st.info(
            "ℹ️ 중개대상물정보 파일 미첨부 모드: 건축물대장 PDF와 아래 입력 텍스트(매물 조건·현장 메모)를 기준으로 분석했습니다."
        )
    elif not st.session_state["cross_check_warnings"]:
        st.info("✅ 교차 검증 결과: HTML과 건축물대장의 건축물용도 및 사용승인일이 일치합니다.")

    render_extraction_tables(
        parsed_result,
        has_land_pdf=raw_data["has_land_pdf"],
        stage2_result=stage2_result,
    )

    if stage2_result:
        render_stage2_results(stage2_result)

    render_stage3_results(
        parsed_result=parsed_result,
        cross_check_warnings=st.session_state["cross_check_warnings"],
        stage2_result=stage2_result,
        report=stage3_report,
        blog_html=blog_html,
        sangga_ad_text=sangga_ad_text,
        daangn_text=daangn_text,
        stage3_error=stage3_error,
        field_memo=raw_data.get("field_memo", ""),
        current_gemini_key=gemini_api_key,
    )

    if raw_data.get("field_memo"):
        with st.container(border=True):
            st.subheader("📝 현장 메모 및 점주 인터뷰")
            st.write(raw_data["field_memo"])

    render_raw_text_preview(raw_data, expanded=False)
