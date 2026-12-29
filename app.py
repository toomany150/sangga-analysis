from __future__ import annotations

import base64
import hmac
import io
import json
import os
import re
import time
import zipfile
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
from proposal_service import generate_customer_proposal_files
from report_service import (
    build_combined_asdie_text,
    build_daangn_ad_text,
    build_naver_ad_text,
    build_naver_blog_text,
    generate_stage3_ai_report,
)
from residential_ui import (
    init_residential_session_state,
    render_residential_mode,
    reset_residential_state,
)
from storage_service import (
    SUPABASE_CREATE_TABLE_SQL,
    check_supabase_table_ready,
    delete_analysis_record,
    list_saved_analyses,
    load_analysis_record,
    save_analysis_record,
)

# -----------------------------------------------------------------------------
# 1. 환경 설정 및 페이지 기본 구성
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

st.set_page_config(
    page_title="참좋은상권분석 · 참좋은주거분석",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

GEMINI_MODEL_NAME = "gemini-3.5-flash"
GEMINI_EXTRACT_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
)
GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
)


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def cached_stage2_external_analysis(
    jibun_address: str,
    road_address: str,
    html_location: str,
    pnu_19: str,
    has_land_pdf: bool,
    _kakao_api_key: str,
    _data_go_kr_key: str,
    _vworld_api_key: str,
) -> dict[str, Any]:
    """동일 주소/PNU 재조회 시 1시간 캐시로 즉시 반환하는 외부 API 래퍼."""
    return run_stage2_external_analysis(
        kakao_api_key=_kakao_api_key,
        data_go_kr_key=_data_go_kr_key,
        jibun_address=jibun_address,
        road_address=road_address,
        html_location=html_location,
        pnu_19=pnu_19,
        has_land_pdf=has_land_pdf,
        vworld_api_key=_vworld_api_key,
    )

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
        pass

    return default


def init_session_state() -> None:
    """다중 사용자 동시 접속 시 데이터 격리를 위해 모든 상태를 세션 단위로 초기화합니다."""
    defaults: dict[str, Any] = {
        "active_mode": "commercial",  # "commercial" | "residential"
        "authenticated": False,
        "auth_error": "",
        "extracted_raw": None,
        "parsed_result": None,
        "cross_check_warnings": [],
        "stage2_result": None,
        "stage3_report": None,
        "stage3_error": "",
        "blog_text": "",
        "naver_ad_text": "",
        "daangn_text": "",
        "daangn_body_len": 0,
        "proposal_photo_bytes": None,
        "current_record_id": None,
        "storage_notice": "",
        "analysis_status": None,  # "success" | "no_api_key" | "error"
        "analysis_message": "",
        "field_memo": "",
        "site_checklist": {
            "micro_location": [],
            "facilities": [],
            "price_level": None,
        },
        "uploader_reset_nonce": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    init_residential_session_state()


def reset_analysis_state() -> None:
    """현재 접속 사용자의 분석 데이터만 초기화합니다."""
    st.session_state["extracted_raw"] = None
    st.session_state["parsed_result"] = None
    st.session_state["cross_check_warnings"] = []
    st.session_state["stage2_result"] = None
    st.session_state["stage3_report"] = None
    st.session_state["stage3_error"] = ""
    st.session_state["blog_text"] = ""
    st.session_state["naver_ad_text"] = ""
    st.session_state["daangn_text"] = ""
    st.session_state["daangn_body_len"] = 0
    st.session_state["proposal_photo_bytes"] = None
    st.session_state["current_record_id"] = None
    st.session_state["storage_notice"] = ""
    st.session_state["analysis_status"] = None
    st.session_state["analysis_message"] = ""
    st.session_state["field_memo"] = ""
    st.session_state["site_checklist"] = {
        "micro_location": [],
        "facilities": [],
        "price_level": None,
    }
    st.session_state["uploader_reset_nonce"] += 1


# -----------------------------------------------------------------------------
# 2. Pydantic 구조화 추출 스키마 (1단계 서류 추출)
# -----------------------------------------------------------------------------
class HtmlListingInfo(BaseModel):
    소재지: str = Field(default="미기재", description="중개대상물 소재지 주소")
    전용면적: str = Field(default="미기재", description="전용면적(㎡), 단위 포함 표기")
    계약면적: str = Field(default="미기재", description="계약면적(㎡), 단위 포함 표기")
    해당층_총층: str = Field(default="미기재", description="해당층/총층 (예: 1층 / 5층)")
    보증금: str = Field(
        default="미기재",
        description="임대 보증금, 전세금, 또는 주거 매매 물건의 매매가(희망가) 금액",
    )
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
        description="상대보호구역(학교정화구역), 절대보호구역 등 업종 인허가 관련 행위제한 핵심 사항 요약",
    )


class CrossCheckAssessment(BaseModel):
    건축물용도_불일치: bool = Field(
        default=False,
        description="HTML 표기 건축물용도와 건축물대장 실제 건축물용도가 실질적으로 다르면 true",
    )
    건축물용도_불일치_사유: str = Field(
        default="",
        description="건축물용도 불일치 시 구체적 차이 설명",
    )
    사용승인일_불일치: bool = Field(
        default=False,
        description="HTML 사용승인일과 건축물대장 사용승인일의 실제 날짜가 다르면 true",
    )
    사용승인일_불일치_사유: str = Field(
        default="",
        description="사용승인일 불일치 시 구체적 차이 설명",
    )


class InternalBrokerageInfo(BaseModel):
    관리_매물번호: str = Field(
        default="없음",
        description="매물장·메모에 있는 관리 매물번호(앞의 #, ## 기호는 반드시 제거한 순수 번호, 예: 부상임HD94). 없으면 '없음'",
    )
    임대인_이름: str = Field(
        default="없음",
        description="임대인(매도인·소유자·집주인) 이름. 문서/메모에 없으면 '없음'",
    )
    임대인_연락처: str = Field(
        default="없음",
        description="임대인(매도인·소유자) 전화번호·휴대폰 번호. 없으면 '없음'",
    )
    임대인_통신사: str = Field(
        default="없음",
        description="임대인 연락처 통신사 (SKT, KT, LGU+, 알뜰폰 등). 없으면 '없음'",
    )
    임차인_이름: str = Field(
        default="없음",
        description="임차인(세입자·현재 점주) 이름. 없으면 '없음'",
    )
    임차인_연락처: str = Field(
        default="없음",
        description="임차인(세입자·현재 점주) 전화번호·휴대폰 번호. 없으면 '없음'",
    )
    물건_비밀번호: str = Field(
        default="없음",
        description="현관·공동현관·출입문·도어락·호실·열쇠함 등 물건 비밀번호 및 출입 방법. 없으면 '없음'",
    )
    고객상담_요약: list[str] = Field(
        default_factory=list,
        description=(
            "고객 상담 내용(매수·임차 문의 손님 상담, 브리핑/현장방문 반응, 희망 조건·금액, 진행 상태 등)이 있으면 "
            "긴 서술형 문장 대신 핵심만 1줄 개조식(요약식) 항목 리스트로 정리 "
            "(예: ['12/15 카페 손님: 보증금 2,000만원 조정 시 재방문 희망', '프랜차이즈 문의: 전기 증설 가능 여부 확인 요청']). "
            "고객 상담 내용이 없으면 빈 배열 []"
        ),
    )
    상담_내용: str = Field(
        default="없음",
        description=(
            "임대인·임차인·점주 통화 및 내부 협의 내용(퇴거 일정, 권리금·임대료 조율 폭, 주의사항 등)을 "
            "긴 서술형 대신 줄바꿈된 개조식 핵심 요약으로 정리. 없으면 '없음'"
        ),
    )


class DocumentExtractionResult(BaseModel):
    html_info: HtmlListingInfo
    building_ledger: BuildingLedgerInfo
    land_use_plan: Optional[LandUsePlanInfo] = Field(
        default=None,
        description="토지이용계획확인서가 첨부된 경우에만 채우고, 미첨부 시 null",
    )
    cross_check: CrossCheckAssessment
    internal_info: InternalBrokerageInfo = Field(
        default_factory=InternalBrokerageInfo,
        description="사무소 내부 전용 정보(임대인·임차인·비밀번호·상담내용)",
    )


# -----------------------------------------------------------------------------
# 3. 서류 텍스트 정제·파싱 및 교차 검증 유틸리티
# -----------------------------------------------------------------------------
def decode_html_bytes(file_bytes: bytes) -> str:
    """한국어 HTML/TXT 파일의 인코딩(UTF-8/CP949/EUC-KR)을 안전하게 디코딩합니다."""
    for encoding in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="replace")


def clean_invisible_chars(text: str) -> str:
    """줄바꿈 방지용 유니코드(\\u2060, \\u200b 등)를 제거하고 공백을 정리합니다."""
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


def _needs_pdf_vision(extracted_text: str) -> bool:
    """pypdf 텍스트가 비어 있거나 스캔·인코딩 깨짐 PDF(한글 25자 미만)인지 판별합니다."""
    text = (extracted_text or "").strip()
    if len(text) < 150:
        return True
    hangul_count = len(re.findall(r"[가-힣]", text))
    return hangul_count < 25


# -----------------------------------------------------------------------------
# 4. Gemini 1단계 구조화 추출 호출 (텍스트 + 스캔 PDF 멀티모달 자동 지원)
# -----------------------------------------------------------------------------
def extract_structured_data_with_gemini(
    api_key: str,
    html_text: str,
    building_pdf_text: str,
    land_pdf_text: Optional[str],
    field_memo: str,
    building_pdf_bytes: Optional[bytes] = None,
    land_pdf_bytes: Optional[bytes] = None,
) -> DocumentExtractionResult:
    """Gemini와 Pydantic 스키마를 사용해 서류(스캔 PDF 직접 인식 포함) 및 텍스트 메모에서 구조화 데이터를 추출합니다."""
    client = genai.Client(api_key=api_key)
    has_html = bool((html_text or "").strip())
    use_bld_vision = bool(building_pdf_bytes) and _needs_pdf_vision(building_pdf_text)
    use_land_vision = bool(land_pdf_bytes) and _needs_pdf_vision(land_pdf_text or "")

    system_instruction = (
        "당신은 대한민국 상업용 부동산(상가) 전문 공인중개사 보조 AI입니다. "
        "제공된 (선택) 중개대상물정보 HTML/TXT 본문, 건축물대장 PDF(본문 또는 첨부 PDF 원본 이미지), "
        "(선택) 토지이용계획확인서 PDF, 그리고 하단 텍스트 입력창(매물 조건·현장 메모·점주 인터뷰)에서 "
        "사실에 근거한 정확한 정보만 JSON 스키마에 맞춰 추출하세요.\n"
        "- 첨부된 PDF 문서가 있는 경우 표 안의 글자(지번주소, 도로명주소, 19자리 고유번호 PNU, 주용도·층별용도, 사용승인일, 주구조)를 꼼꼼히 판독해 building_ledger에 빠짐없이 채우세요.\n"
        "- 문서나 텍스트에 없는 정보는 추측하지 말고 '미기재'로 표기하세요.\n"
        "- 중개대상물정보 HTML이 미첨부된 경우, [4. 현장 메모 및 매물 조건 텍스트]와 [2. 건축물대장 PDF]에서 "
        "소재지, 전용면적(㎡), 계약면적(㎡), 해당층/총층, 보증금(주거 매매 물건은 매매가·전세는 전세금을 보증금 필드에 기재), "
        "월세, 관리비, 권리금, 주차대수, 건축물용도, 사용승인일을 "
        "최대한 정확히 추출해 html_info 필드에 채워 넣으세요.\n"
        "- 면적은 반드시 제곱미터(㎡) 단위로만 표기하고 비법정 단위('평')는 쓰지 마세요.\n"
        "- 건축물대장의 19자리 고유번호(PNU)는 하이픈(-)과 공백을 모두 제거한 숫자 19자리로 추출하세요.\n"
        "- 토지이용계획확인서가 미첨부된 경우 land_use_plan은 반드시 null로 반환하세요.\n"
        "- cross_check는 중개대상물정보 HTML이 첨부된 경우에만 HTML의 '표기된_건축물용도' 및 '사용승인일'을 "
        "건축물대장의 실제 내용과 대조해 실질적 불일치가 있으면 true와 사유를 작성하세요. "
        "HTML이 미첨부된 경우 불일치 항목은 반드시 false로 반환하세요.\n"
        "- internal_info에는 [1. 중개대상물정보 HTML/TXT] 또는 [4. 현장 메모 · 매물 조건 · 점주 인터뷰]에 기재된 "
        "관리 매물번호(앞의 #, ## 기호 제거), 임대인(매도인·소유자) 이름·연락처·통신사, 임차인(세입자·점주) 이름·연락처, 물건 비밀번호(현관·도어락·키박스 등)를 정확히 추출하세요.\n"
        "- 특히 고객 상담 내용(문의 손님·브리핑·현장 안내·희망 조건·진행 상황 등)이 있으면 internal_info.고객상담_요약에 "
        "서술형('~입니다/~습니다/~하셨습니다')을 빼고 한눈에 읽히는 1줄 개조식 요약 목록으로 정리하세요. "
        "임대인·임차인 통화/협의 메모 역시 internal_info.상담_내용에 간결한 요약식으로 정리하고, 없는 항목은 '없음'(리스트는 [])으로 표기하세요."
    )

    html_section = (
        html_text
        if has_html
        else "(미첨부 — 아래 [4. 현장 메모 및 매물 조건 텍스트]와 [2. 건축물대장 PDF]에서 매물 조건·임대정보를 추출해 html_info에 채워 넣으세요. cross_check 불일치 항목은 모두 false로 반환하세요.)"
    )
    building_section = (
        "(이미지·스캔 기반 PDF이므로 함께 첨부된 건축물대장 PDF 파일 원본을 직접 시각 판독하여 building_ledger 전 항목을 추출하세요.)"
        if use_bld_vision
        else building_pdf_text
    )
    if use_land_vision:
        land_section = "(이미지·스캔 기반 PDF이므로 함께 첨부된 토지이용계획확인서 PDF 파일 원본을 직접 시각 판독하여 land_use_plan을 추출하세요.)"
    elif land_pdf_text:
        land_section = land_pdf_text
    else:
        land_section = "(미첨부 — land_use_plan 필드는 반드시 null로 반환하세요.)"
    memo_section = field_memo.strip() if field_memo.strip() else "(입력 없음)"

    prompt = (
        "아래 상가 서류 원문(및 첨부 PDF 원본)과 매물 조건 텍스트를 분석하여 지정된 JSON 스키마로 추출하고 교차 검증 결과를 작성해 주세요.\n\n"
        "==================== [1. 중개대상물정보 HTML/TXT 원문] ====================\n"
        f"{html_section}\n\n"
        "==================== [2. 건축물대장 PDF 원문] ====================\n"
        f"{building_section}\n\n"
        "==================== [3. 토지이용계획확인서 PDF 원문] ====================\n"
        f"{land_section}\n\n"
        "==================== [4. 현장 메모 · 매물 조건 · 점주 인터뷰 텍스트] ====================\n"
        f"{memo_section}\n"
    )

    contents_payload: Any = prompt
    if use_bld_vision or use_land_vision:
        parts: list[Any] = [prompt]
        if use_bld_vision and building_pdf_bytes:
            parts.append(
                types.Part.from_bytes(data=building_pdf_bytes, mime_type="application/pdf")
            )
        if use_land_vision and land_pdf_bytes:
            parts.append(
                types.Part.from_bytes(data=land_pdf_bytes, mime_type="application/pdf")
            )
        contents_payload = parts

    response = None
    last_error: Optional[Exception] = None
    for model_name in GEMINI_EXTRACT_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents_payload,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=DocumentExtractionResult,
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
                        contents=contents_payload,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.0,
                            response_mime_type="application/json",
                            response_schema=DocumentExtractionResult,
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
# 5. 화면 표시용 헬퍼 (중복 제거 · 입지/상권 전 데이터 누락 없이 정리)
# -----------------------------------------------------------------------------
def make_kv_dataframe(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["항목", "추출 내용"])


def _safe_filename_slug(text: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", (text or "").strip())
    return cleaned[:40] if cleaned else "상가매물"


def _build_record_title(parsed_result: dict[str, Any]) -> tuple[str, str]:
    """저장 목록에 표시할 깔끔한 매물 제목과 주소를 생성합니다."""
    h = parsed_result.get("html_info") or {}
    l = parsed_result.get("building_ledger") or {}
    addr = (
        l.get("지번주소")
        if l.get("지번주소") not in ("", "미기재", None)
        else (l.get("도로명주소") or h.get("소재지") or "상가 매물")
    )
    area = h.get("전용면적", "")
    rent = f"{h.get('보증금', '')}/{h.get('월세', '')}".strip("/")
    meta_bits = [b for b in (area, rent) if b and b != "미기재" and b != "미기재/미기재"]
    title = f"{addr} ({' · '.join(meta_bits)})" if meta_bits else addr
    return title, addr


def render_core_kpi_and_data_panel(
    parsed_dict: dict[str, Any],
    has_land_pdf: bool,
    stage2_result: Optional[dict[str, Any]],
) -> None:
    """상단 핵심 요약 KPI와 1·2·4단계 입지·상권 원본 데이터 표를 중복 없이 깔끔하게 표시합니다."""
    html_info = parsed_dict.get("html_info") or {}
    ledger = parsed_dict.get("building_ledger") or {}
    land_pdf = parsed_dict.get("land_use_plan")
    land_auto = (stage2_result or {}).get("land_use_auto") or {}
    effective_land = land_pdf if (has_land_pdf and land_pdf) else (
        land_auto.get("land_use_plan") if (land_auto and land_auto.get("success")) else None
    )

    backdrop = (stage2_result or {}).get("precision_backdrop") or {}
    res_500 = backdrop.get("residential_500m") or {}
    bus_info = backdrop.get("bus_stops") or {}
    pop_info = backdrop.get("population") or {}
    age_pop_info = backdrop.get("age_population") or {}
    anchor_info = backdrop.get("anchor_brands") or {}
    region_info = backdrop.get("region") or {}

    pnu_value = ledger.get("고유번호_PNU", "미기재")
    tot_units = int(res_500.get("total_residential_units", 0))

    # 핵심 요약 KPI 4칸 (중복 제거 — 가장 중요한 4개 숫자만 한 줄로)
    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        st.metric(
            "전용면적 / 층수",
            html_info.get("전용면적", "미기재"),
            delta=html_info.get("해당층_총층", "미기재"),
            border=True,
        )
    with kpi_cols[1]:
        st.metric(
            "보증금 / 월세",
            f"{html_info.get('보증금', '미기재')} / {html_info.get('월세', '미기재')}",
            delta=f"관리비 {html_info.get('관리비', '미기재')}",
            border=True,
        )
    with kpi_cols[2]:
        zoning_val = effective_land.get("용도지역", "미확인") if effective_land else "미확인"
        st.metric(
            "500m 배후 세대·호수",
            f"{tot_units:,}세대·호" if tot_units else f"{int(res_500.get('complex_count', 0))}개 단지",
            delta=zoning_val[:18],
            border=True,
        )
    with kpi_cols[3]:
        if pop_info.get("success") and pop_info.get("stats"):
            ps = pop_info["stats"]
            if age_pop_info.get("success") and age_pop_info.get("stats"):
                a_st = age_pop_info["stats"]
                dom_lbl = str(a_st.get("주력_연령층") or "").split(" ")[0]
                if "20~30" in dom_lbl:
                    kpi4_delta = f"주력 20~30대 {a_st.get('20_30대_비중', 0)}%"
                elif "40~50" in dom_lbl:
                    kpi4_delta = f"주력 40~50대 {a_st.get('40_50대_비중', 0)}%"
                elif "60" in dom_lbl:
                    kpi4_delta = f"주력 60대+ {a_st.get('60대이상_비중', 0)}%"
                else:
                    kpi4_delta = f"20~30대 {a_st.get('20_30대_비중', 0)}%"
            elif bus_info.get("success"):
                kpi4_delta = f"버스 300m {bus_info.get('count_300m', 0)}개소"
            else:
                kpi4_delta = f"{int(ps.get('총_세대수', 0)):,}세대"
            st.metric(
                f"{region_info.get('dong') or '행정동'} 인구",
                f"{int(ps.get('총_인구수', 0)):,}명",
                delta=kpi4_delta,
                border=True,
            )
        else:
            st.metric(
                "버스정류장 (300m/500m)",
                f"{bus_info.get('count_300m', '-')} / {bus_info.get('count_500m', '-')}" if bus_info.get("success") else "조회 대기",
                delta=f"PNU {pnu_value[-6:]}" if len(pnu_value) >= 6 else None,
                border=True,
            )

    # 입지·상권 전체 원본 데이터 표 (누락 0건 — 7개 깔끔한 탭으로 통합)
    with st.expander("📊 입지·상권·서류 전체 정밀 데이터 표 보기 (1·2·4단계)", expanded=False):
        t_doc, t_land, t_fac, t_store, t_res, t_trans, t_anchor = st.tabs(
            [
                "1. 매물·건축물대장",
                "2. 토지이용계획",
                "3. 집객시설(300·500m)",
                "4. 업종분포(300·500·1000m)",
                "5. 500m 주거세대수",
                "6. 버스·행정동·연령별 인구",
                "7. 앵커 브랜드",
            ]
        )

        with t_doc:
            c1, c2 = st.columns(2)
            with c1:
                st.caption("매물 조건·임대정보 (HTML / 입력 텍스트)")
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
                        ("표기 건축물용도", html_info.get("표기된_건축물용도", "미기재")),
                        ("표기 사용승인일", html_info.get("사용승인일", "미기재")),
                    ]
                )
                st.dataframe(html_df, hide_index=True, width="stretch", alt="매물 조건 및 임대정보 표")
            with c2:
                st.caption("건축물대장 실제 정보")
                ledger_df = make_kv_dataframe(
                    [
                        ("지번 주소", ledger.get("지번주소", "미기재")),
                        ("도로명주소", ledger.get("도로명주소", "미기재")),
                        ("19자리 PNU", pnu_value),
                        ("실제 건축물 용도", ledger.get("실제_건축물용도", "미기재")),
                        ("사용승인일", ledger.get("사용승인일", "미기재")),
                        ("주구조", ledger.get("주구조", "미기재")),
                    ]
                )
                st.dataframe(ledger_df, hide_index=True, width="stretch", alt="건축물대장 실제 정보 표")

        with t_land:
            if has_land_pdf and land_pdf:
                st.badge("첨부 PDF 추출", color="blue")
                land_df = make_kv_dataframe(
                    [
                        ("용도지역", land_pdf.get("용도지역", "미기재")),
                        ("용도지구", land_pdf.get("용도지구", "미기재")),
                        ("행위제한 핵심 사항", land_pdf.get("행위제한_핵심사항", "미기재")),
                    ]
                )
                st.dataframe(land_df, hide_index=True, width="stretch", alt="토지이용계획 PDF 추출 표")
            elif land_auto and land_auto.get("success") and land_auto.get("land_use_plan"):
                ap = land_auto["land_use_plan"]
                st.badge(f"PNU API 자동조회 ({land_auto.get('source_label', '')})", color="green")
                if land_auto.get("notice"):
                    st.caption(land_auto["notice"])
                land_df = make_kv_dataframe(
                    [
                        ("조회 PNU (19자리)", land_auto.get("query_pnu", pnu_value)),
                        ("용도지역", ap.get("용도지역", "미기재")),
                        ("용도지구", ap.get("용도지구", "미기재")),
                        ("행위제한 핵심 사항", ap.get("행위제한_핵심사항", "미기재")),
                    ]
                )
                st.dataframe(land_df, hide_index=True, width="stretch", alt="PNU 기반 토지이용계획 표")
            else:
                st.info("토지이용계획 조회 정보가 없습니다.")

        with t_fac:
            facilities = (stage2_result or {}).get("facilities") or {}
            fac_rows = facilities.get("rows") or []
            if fac_rows:
                st.dataframe(
                    pd.DataFrame(fac_rows),
                    hide_index=True,
                    width="stretch",
                    alt="반경 300m 및 500m 핵심 집객시설 표",
                )
                schools_200 = facilities.get("schools_within_200m") or []
                if schools_200:
                    st.warning(
                        f"🏫 반경 200m 이내 학교 감지: {', '.join(schools_200)} — 상대보호구역(학교정화구역) 확인 필요"
                    )
            else:
                st.info("집객시설 조회 데이터가 없습니다.")

        with t_store:
            stores = (stage2_result or {}).get("commercial_stores") or {}
            store_rows = stores.get("rows") or []
            if store_rows:
                color = "green" if stores.get("source") == "public_data" else "orange"
                st.badge(stores.get("source_label", "상권 데이터"), color=color)
                totals = stores.get("radius_totals") or {}
                if totals:
                    st.caption(
                        f"전체 영업 점포 수 — 300m: {totals.get(300, 0):,}개 · "
                        f"500m: {totals.get(500, 0):,}개 · 1,000m: {totals.get(1000, 0):,}개"
                    )
                st.dataframe(
                    pd.DataFrame(store_rows, columns=["업종", "반경 300m", "반경 500m", "반경 1,000m"]),
                    hide_index=True,
                    width="stretch",
                    alt="반경별 업종 점포 수 비교표",
                )
            else:
                st.info("업종 분포 데이터가 없습니다.")

        with t_res:
            st.badge(res_500.get("source_label", "배후 주거"), color="green")
            st.caption(
                f"탐색 {int(res_500.get('complex_count', 0))}개 단지 · 실측 {int(res_500.get('verified_complex_count', 0))}개 단지 · "
                f"공동주택 {int(res_500.get('total_households', 0)):,}세대 + 오피스텔 {int(res_500.get('total_officetel_units', 0)):,}호"
            )
            res_rows = res_500.get("rows") or []
            if res_rows:
                st.dataframe(
                    pd.DataFrame(res_rows),
                    hide_index=True,
                    width="stretch",
                    alt="반경 500m 아파트 및 오피스텔 배후 세대수 표",
                )
            else:
                st.info("반경 500m 내 확인된 주거단지가 없습니다.")

        with t_trans:
            col_b, col_p = st.columns(2)
            with col_b:
                st.caption("반경 300m·500m 버스정류장 (국토부 TAGO)")
                if bus_info.get("success"):
                    st.badge(
                        f"300m {bus_info.get('count_300m', 0)}개소 / 500m {bus_info.get('count_500m', 0)}개소",
                        color="green",
                    )
                    if bus_info.get("rows"):
                        st.dataframe(
                            pd.DataFrame(bus_info["rows"]),
                            hide_index=True,
                            width="stretch",
                            alt="반경 500m 이내 버스정류장 목록",
                        )
                else:
                    st.info(bus_info.get("notice") or "버스정류장 조회 정보 없음")
            with col_p:
                st.caption("행정동 주민등록 인구통계 (행정안전부)")
                if pop_info.get("success") and pop_info.get("stats"):
                    ps = pop_info["stats"]
                    st.badge(f"{ps.get('행정동명', '')} ({ps.get('기준년월', '')})", color="green")
                    pop_df = make_kv_dataframe(
                        [
                            ("총 인구수", f"{int(ps.get('총_인구수', 0)):,}명"),
                            ("총 세대수", f"{int(ps.get('총_세대수', 0)):,}세대"),
                            ("세대당 인구", f"{ps.get('세대당_인구', 0)}명"),
                            ("남녀 비율", f"남 {int(ps.get('남자_인구수', 0)):,} / 여 {int(ps.get('여자_인구수', 0)):,} ({ps.get('남녀_비율', '')})"),
                        ]
                    )
                    st.dataframe(pop_df, hide_index=True, width="stretch", alt="행정동 주민등록 인구통계 표")
                else:
                    st.info(pop_info.get("notice") or "행정동 인구 조회 정보 없음")

                st.caption("연령대별 인구 비중 (행정안전부)")
                if age_pop_info.get("success") and age_pop_info.get("rows"):
                    st.badge(age_pop_info.get("summary", "연령대별 인구 집계"), color="blue")
                    st.dataframe(
                        pd.DataFrame(age_pop_info["rows"]),
                        hide_index=True,
                        width="stretch",
                        alt="행정동 연령대별 인구 비중 표",
                    )
                else:
                    st.info(age_pop_info.get("notice") or "연령대별 인구 조회 정보 없음")

        with t_anchor:
            st.caption("반경 300m·500m 검증 앵커 브랜드 입점 현황 (카카오 로컬)")
            if anchor_info.get("success") and anchor_info.get("rows"):
                st.badge(anchor_info.get("summary", "앵커 브랜드 입점"), color="green")
                st.dataframe(
                    pd.DataFrame(anchor_info["rows"]),
                    hide_index=True,
                    width="stretch",
                    alt="반경 300m 및 500m 검증 앵커 브랜드 표",
                )
            else:
                st.info(
                    anchor_info.get("notice")
                    or "반경 500m 이내 주요 앵커 브랜드(스타벅스·올리브영·다이소 등)가 탐지되지 않았습니다."
                )


def render_direct_multi_download_button(
    files: list[tuple[str, bytes, str]],
    button_label: str = "📥 전체 파일 일괄 다운로드 (5종)",
    widget_key: str = "multi_dl_btn",
) -> None:
    """사용자 클릭 제스처를 직접 유지하는 HTML 버튼으로 5종 파일을 한 번에 다운로드합니다."""
    payload = [
        {
            "name": fname,
            "b64": base64.b64encode(data).decode("ascii"),
            "mime": mime,
        }
        for fname, data, mime in files
        if data
    ]
    if not payload:
        return
    files_json = json.dumps(payload, ensure_ascii=False)
    html_code = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Malgun Gothic", sans-serif;
  }}
  .dl-btn {{
    width: 100%;
    height: 38px;
    border: none;
    border-radius: 8px;
    background: #FF4B4B;
    color: #FFFFFF;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    transition: background 0.15s ease;
  }}
  .dl-btn:hover {{ background: #E03E3E; }}
  .dl-btn:active {{ transform: scale(0.99); }}
</style>
</head>
<body>
<button id="btn_{widget_key}" class="dl-btn" type="button">{button_label}</button>
<script>
(function() {{
  const files = {files_json};
  const btn = document.getElementById('btn_{widget_key}');
  function b64ToBlob(b64, mime) {{
    const bin = atob(b64);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return new Blob([arr], {{ type: mime }});
  }}
  btn.addEventListener('click', function() {{
    const orig = btn.textContent;
    btn.textContent = '⏳ 5종 다운로드 중...';
    files.forEach((f, idx) => {{
      setTimeout(() => {{
        const blob = b64ToBlob(f.b64, f.mime);
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = f.name;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 20000);
        if (idx === files.length - 1) {{
          setTimeout(() => {{ btn.textContent = '✅ 5종 다운로드 완료!'; }}, 250);
          setTimeout(() => {{ btn.textContent = orig; }}, 3000);
        }}
      }}, idx * 250);
    }});
  }});
}})();
</script>
</body>
</html>"""
    components.html(html_code, height=42)


def trigger_multi_file_download(files: list[tuple[str, bytes, str]]) -> None:
    """압축(ZIP) 없이 여러 개별 파일을 브라우저 다운로드 폴더로 순차 자동 다운로드합니다."""
    payload = [
        {
            "name": fname,
            "b64": base64.b64encode(data).decode("ascii"),
            "mime": mime,
        }
        for fname, data, mime in files
        if data
    ]
    if not payload:
        return
    nonce = time.time_ns()
    files_json = json.dumps(payload, ensure_ascii=False)
    html_code = f"""<!DOCTYPE html>
<html><body><script>
// trigger_nonce: {nonce}
(function() {{
  const files = {files_json};
  function b64ToBlob(b64, mime) {{
    const bin = atob(b64);
    const len = bin.length;
    const arr = new Uint8Array(len);
    for (let i = 0; i < len; i++) arr[i] = bin.charCodeAt(i);
    return new Blob([arr], {{ type: mime }});
  }}
  files.forEach((f, idx) => {{
    setTimeout(() => {{
      const blob = b64ToBlob(f.b64, f.mime);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = f.name;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 20000);
    }}, idx * 320);
  }});
}})();
</script></body></html>"""
    components.html(html_code, height=0, width=0)


def render_direct_folder_save_widget(
    files: list[tuple[str, bytes, str]],
    widget_key: str,
) -> None:
    """브라우저 File System Access API(Chrome/Edge)로 사용자가 지정한 PC 폴더에 5종 파일을 한 번에 직접 저장합니다."""
    payload = [
        {
            "name": fname,
            "b64": base64.b64encode(data).decode("ascii"),
            "mime": mime,
        }
        for fname, data, mime in files
        if data
    ]
    if not payload:
        return
    files_json = json.dumps(payload, ensure_ascii=False)
    html_code = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  body {{
    margin: 0;
    padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Malgun Gothic", sans-serif;
    background: transparent;
  }}
  .wrap {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    padding: 8px 12px;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    background: #F8FAFC;
  }}
  .path-box {{
    flex: 1;
    min-width: 210px;
    padding: 7px 11px;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    background: #FFFFFF;
    font-size: 13px;
    color: #334155;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .btn {{
    padding: 7px 13px;
    border-radius: 6px;
    border: 1px solid #CBD5E1;
    background: #FFFFFF;
    color: #0F172A;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }}
  .btn:hover {{ background: #F1F5F9; }}
  .btn-primary {{
    background: #1B365D;
    color: #FFFFFF;
    border-color: #1B365D;
  }}
  .btn-primary:hover {{ background: #26487A; }}
  .status {{
    width: 100%;
    font-size: 12px;
    color: #475569;
    margin-top: 2px;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div id="pathBox_{widget_key}" class="path-box">📁 저장할 폴더가 아직 지정되지 않았습니다 (기본: 다운로드 폴더)</div>
  <button id="pickBtn_{widget_key}" class="btn" type="button">📂 저장 폴더 지정</button>
  <button id="saveBtn_{widget_key}" class="btn btn-primary" type="button">📥 지정 폴더로 5종 한 번에 저장</button>
  <div id="status_{widget_key}" class="status">Chrome/Edge에서 폴더를 1회 지정하면 5개 파일이 압축 없이 해당 폴더로 바로 저장됩니다.</div>
</div>
<script>
(function() {{
  const files = {files_json};
  let dirHandle = null;
  const pathBox = document.getElementById('pathBox_{widget_key}');
  const statusEl = document.getElementById('status_{widget_key}');
  const pickBtn = document.getElementById('pickBtn_{widget_key}');
  const saveBtn = document.getElementById('saveBtn_{widget_key}');

  function b64ToUint8(b64) {{
    const bin = atob(b64);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return arr;
  }}

  function fallbackDownloadAll() {{
    files.forEach((f, idx) => {{
      setTimeout(() => {{
        const blob = new Blob([b64ToUint8(f.b64)], {{ type: f.mime }});
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = f.name;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 20000);
      }}, idx * 320);
    }});
    statusEl.textContent = '📥 브라우저 기본 다운로드 폴더로 5개 파일 다운로드를 시작했습니다.';
  }}

  pickBtn.addEventListener('click', async () => {{
    if (!window.showDirectoryPicker) {{
      statusEl.textContent = '⚠️ 현재 브라우저는 폴더 직접 지정을 지원하지 않아 기본 다운로드 폴더로 저장됩니다.';
      return;
    }}
    try {{
      dirHandle = await window.showDirectoryPicker({{ mode: 'readwrite' }});
      pathBox.textContent = '📁 지정된 폴더: ' + dirHandle.name;
      statusEl.textContent = '✅ 폴더 지정 완료! 이제 [지정 폴더로 5종 한 번에 저장]을 누르세요.';
    }} catch (e) {{
      if (e && e.name !== 'AbortError') {{
        statusEl.textContent = '⚠️ 폴더 선택 오류: ' + e.message;
      }}
    }}
  }});

  saveBtn.addEventListener('click', async () => {{
    if (!window.showDirectoryPicker) {{
      fallbackDownloadAll();
      return;
    }}
    try {{
      if (!dirHandle) {{
        dirHandle = await window.showDirectoryPicker({{ mode: 'readwrite' }});
        pathBox.textContent = '📁 지정된 폴더: ' + dirHandle.name;
      }}
      let saved = 0;
      for (const f of files) {{
        const fh = await dirHandle.getFileHandle(f.name, {{ create: true }});
        const writable = await fh.createWritable();
        await writable.write(b64ToUint8(f.b64));
        await writable.close();
        saved += 1;
      }}
      statusEl.textContent = '🎉 [' + dirHandle.name + '] 폴더에 ' + saved + '개 파일 저장 완료!';
    }} catch (e) {{
      if (e && e.name === 'AbortError') return;
      statusEl.textContent = '⚠️ 지정 폴더 저장 제한으로 기본 다운로드 폴더로 전환합니다.';
      fallbackDownloadAll();
    }}
  }});
}})();
</script>
</body>
</html>"""
    components.html(html_code, height=96)


def _build_all_outputs_zip(
    blog_text: str,
    naver_ad_text: str,
    daangn_text: str,
    jpg_bytes: bytes,
    pdf_bytes: bytes,
) -> bytes:
    """네이버블로그/네이버광고/당근광고/고객제안서(JPG·PDF) 개별 파일을 한 번에 내려받을 ZIP 바이트를 생성합니다."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("네이버블로그.txt", blog_text.encode("utf-8"))
        zf.writestr("네이버광고.txt", naver_ad_text.encode("utf-8"))
        zf.writestr("당근광고.txt", daangn_text.encode("utf-8"))
        zf.writestr("고객제안서.jpg", jpg_bytes)
        zf.writestr("고객제안서.pdf", pdf_bytes)
    return buf.getvalue()


def render_outputs_and_proposal(
    parsed_result: dict[str, Any],
    cross_check_warnings: list[dict[str, str]],
    stage2_result: Optional[dict[str, Any]],
    report: Optional[dict[str, Any]],
    blog_text: str,
    naver_ad_text: str,
    daangn_text: str,
    daangn_body_len: int,
    stage3_error: str,
    field_memo: str,
    has_html_file: bool,
    has_land_pdf: bool,
    current_gemini_key: str,
    supabase_url: str,
    supabase_key: str,
    site_checklist: Optional[dict[str, Any]] = None,
) -> None:
    """ASDIE 3종 텍스트(네이버블로그/네이버광고/당근광고) + 카톡용 1장 고객제안서(JPG/PDF) + 일괄 다운로드·저장 버튼을 표시합니다."""
    st.divider()

    # 저장본 호환 및 일괄 다운로드용 출력물 사전 준비
    jpg_bytes = b""
    pdf_bytes = b""
    if report:
        if not blog_text:
            blog_text = build_naver_blog_text(
                parsed_result, cross_check_warnings, stage2_result, report, field_memo
            )
        if not naver_ad_text:
            naver_ad_text = build_naver_ad_text(
                parsed_result, cross_check_warnings, stage2_result, report, field_memo
            )
        if not daangn_text:
            daangn_text, daangn_body_len = build_daangn_ad_text(
                parsed_result, stage2_result, report, field_memo
            )
        jpg_bytes, pdf_bytes = generate_customer_proposal_files(
            parsed_result=parsed_result,
            stage2_result=stage2_result,
            report=report,
            field_memo=field_memo,
            photo_bytes=st.session_state.get("proposal_photo_bytes"),
        )

    # 상단 액션 바: 제목 + 저장 + 전체 개별파일 일괄 다운로드(압축 없음) + AI 재생성
    act_c1, act_c2, act_c3, act_c4 = st.columns([2.1, 1.0, 1.5, 1.0])
    with act_c1:
        st.subheader("📦 최종 출력물 (ASDIE 3종 · 고객제안서)")
    with act_c2:
        if st.button("💾 분석 결과 저장", type="primary", width="stretch", key="save_record_btn"):
            if not report:
                st.warning("저장할 AI 분석 리포트가 없습니다.")
            else:
                title, addr = _build_record_title(parsed_result)
                save_payload = {
                    "parsed_result": parsed_result,
                    "cross_check_warnings": cross_check_warnings,
                    "stage2_result": stage2_result,
                    "stage3_report": report,
                    "blog_text": blog_text,
                    "naver_ad_text": naver_ad_text,
                    "daangn_text": daangn_text,
                    "daangn_body_len": daangn_body_len,
                    "field_memo": field_memo,
                    "site_checklist": site_checklist or {},
                    "has_html_file": has_html_file,
                    "has_land_pdf": has_land_pdf,
                }
                ok, rec_id, backend = save_analysis_record(
                    title=title,
                    address=addr,
                    payload=save_payload,
                    supabase_url=supabase_url,
                    supabase_key=supabase_key,
                    record_id=st.session_state.get("current_record_id"),
                )
                if ok:
                    st.session_state["current_record_id"] = rec_id
                    where = "Supabase 클라우드" if backend == "supabase" else "로컬 보관함"
                    st.session_state["storage_notice"] = f"✅ `{title}` 저장 완료 ({where})"
                    st.rerun()
    with act_c3:
        if report:
            render_direct_multi_download_button(
                [
                    ("네이버블로그.txt", blog_text.encode("utf-8"), "text/plain;charset=utf-8"),
                    ("네이버광고.txt", naver_ad_text.encode("utf-8"), "text/plain;charset=utf-8"),
                    ("당근광고.txt", daangn_text.encode("utf-8"), "text/plain;charset=utf-8"),
                    ("고객제안서.jpg", jpg_bytes, "image/jpeg"),
                    ("고객제안서.pdf", pdf_bytes, "application/pdf"),
                ],
                button_label="📥 전체 파일 일괄 다운로드 (5종)",
                widget_key="comm_multi_dl",
            )

    if report:
        render_direct_folder_save_widget(
            [
                ("네이버블로그.txt", blog_text.encode("utf-8"), "text/plain;charset=utf-8"),
                ("네이버광고.txt", naver_ad_text.encode("utf-8"), "text/plain;charset=utf-8"),
                ("당근광고.txt", daangn_text.encode("utf-8"), "text/plain;charset=utf-8"),
                ("고객제안서.jpg", jpg_bytes, "image/jpeg"),
                ("고객제안서.pdf", pdf_bytes, "application/pdf"),
            ],
            widget_key="comm_dir_save",
        )
    with act_c4:
        if st.button("🔄 AI 원고 재생성", width="stretch", key="regen_stage3_btn"):
            if not current_gemini_key:
                st.warning("GEMINI_API_KEY가 설정되어 있지 않습니다.")
            else:
                with st.spinner(f"Gemini ({GEMINI_MODEL_NAME})로 원고를 다시 생성 중입니다..."):
                    try:
                        new_report = generate_stage3_ai_report(
                            api_key=current_gemini_key,
                            parsed_result=parsed_result,
                            cross_check_warnings=cross_check_warnings,
                            stage2_result=stage2_result,
                            field_memo=field_memo,
                            site_checklist=site_checklist,
                        )
                        new_blog = build_naver_blog_text(
                            parsed_result, cross_check_warnings, stage2_result, new_report, field_memo
                        )
                        new_naver_ad = build_naver_ad_text(
                            parsed_result, cross_check_warnings, stage2_result, new_report, field_memo
                        )
                        new_daangn, new_len = build_daangn_ad_text(
                            parsed_result, stage2_result, new_report, field_memo
                        )
                        st.session_state["stage3_report"] = new_report
                        st.session_state["blog_text"] = new_blog
                        st.session_state["naver_ad_text"] = new_naver_ad
                        st.session_state["daangn_text"] = new_daangn
                        st.session_state["daangn_body_len"] = new_len
                        st.session_state["stage3_error"] = ""
                        st.rerun()
                    except Exception as exc:
                        st.session_state["stage3_error"] = str(exc)
                        st.rerun()

    if st.session_state.get("storage_notice"):
        st.success(st.session_state["storage_notice"])

    if stage3_error:
        if "429" in stage3_error or "RESOURCE_EXHAUSTED" in stage3_error:
            friendly_err = (
                "⚠️ 현재 Gemini 무료 API 일일 호출 한도(429)가 모두 소진되었습니다. "
                "잠시 후 다시 시도하시거나 Google AI Studio 결제(종량제) 연결 시 제한 없이 사용하실 수 있습니다."
            )
        else:
            friendly_err = f"3단계 AI 원고 생성 중 오류가 발생했습니다: {stage3_error}"

        if report:
            st.warning(f"{friendly_err} (기존 저장된 원고와 최신 디자인 고객제안서는 아래에서 그대로 이용하실 수 있습니다.)")
        else:
            st.error(friendly_err)
            return

    if not report:
        st.info("AI 리포트가 아직 생성되지 않았습니다. 상단의 'AI 원고 재생성' 버튼을 눌러주세요.")
        return

    # 4개 깔끔한 탭 (순서 고정: 네이버블로그 / 네이버광고 / 당근광고 / 고객제안서)
    tab_blog, tab_naver_ad, tab_daangn, tab_proposal = st.tabs(
        [
            "1. 📝 네이버블로그 (.txt)",
            "2. 🏢 네이버광고 (.txt)",
            "3. 🥕 당근광고 (.txt · 900자)",
            "4. 🖼️ 고객제안서 (JPG / PDF)",
        ]
    )

    with tab_blog:
        st.caption(
            "ASDIE 네이버 블로그 작업용 원고입니다. (입지·상권·4단계 배후 데이터 및 추천 업종 TOP 3 전체 포함, 지도·하단 사무소 카드 제외)"
        )
        st.download_button(
            label="💾 네이버블로그.txt 다운로드",
            data=blog_text.encode("utf-8"),
            file_name="네이버블로그.txt",
            mime="text/plain",
            type="primary",
            width="stretch",
        )
        st.code(blog_text, language="markdown")

    with tab_naver_ad:
        st.caption(
            "ASDIE 네이버부동산 광고 작성용 팩트 중심 원고입니다. (중복·과장·지도·하단 사무소 카드 제외)"
        )
        st.download_button(
            label="💾 네이버광고.txt 다운로드",
            data=naver_ad_text.encode("utf-8"),
            file_name="네이버광고.txt",
            mime="text/plain",
            type="primary",
            width="stretch",
        )
        st.code(naver_ad_text, language="text")

    with tab_daangn:
        st.badge(
            f"본문 공백 포함 {daangn_body_len:,}자 (950자 이내 준수 · 사무소 정보 블록 제외)",
            color="orange",
        )
        st.caption("ASDIE 당근부동산 광고용 원고입니다. 후보 제목 3개 + 900자 내외 핵심 본문이 포함됩니다.")
        st.download_button(
            label="💾 당근광고.txt 다운로드",
            data=daangn_text.encode("utf-8"),
            file_name="당근광고.txt",
            mime="text/plain",
            type="primary",
            width="stretch",
        )
        st.code(daangn_text, language="text")

    with tab_proposal:
        st.caption(
            "고객에게 카카오톡으로 바로 전송할 수 있는 1장(A4) 상가 입지·상권 고객제안서입니다. "
            "대표 사진을 올리면 좌측 상단에 깔끔하게 자동 배치되며 상단 일괄 다운로드에도 자동 반영됩니다."
        )
        extra_photo = st.file_uploader(
            "대표 외관/내부 사진 변경 또는 추가 (선택 · .jpg / .png)",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"proposal_photo_override_{st.session_state['uploader_reset_nonce']}",
        )
        if extra_photo is not None:
            new_photo_bytes = extra_photo.getvalue()
            if st.session_state.get("proposal_photo_bytes") != new_photo_bytes:
                st.session_state["proposal_photo_bytes"] = new_photo_bytes
                st.rerun()

        dl_c1, dl_c2 = st.columns(2)
        with dl_c1:
            st.download_button(
                label="🖼️ 고객제안서.jpg 다운로드 (카톡 전송용)",
                data=jpg_bytes,
                file_name="고객제안서.jpg",
                mime="image/jpeg",
                type="primary",
                width="stretch",
            )
        with dl_c2:
            st.download_button(
                label="📄 고객제안서.pdf 다운로드 (A4 1장)",
                data=pdf_bytes,
                file_name="고객제안서.pdf",
                mime="application/pdf",
                width="stretch",
            )

        st.image(
            jpg_bytes,
            caption="카톡 전송용 1장 고객제안서 (A4 미리보기)",
            width="stretch",
        )


def _to_concise_consult_bullets(raw_items: Any) -> list[str]:
    """긴 서술형 상담 기록을 가독성 높은 개조식(요약식) 글머리 목록으로 변환합니다."""
    if isinstance(raw_items, list):
        chunks: list[str] = [str(x).strip() for x in raw_items if str(x).strip()]
    else:
        txt = str(raw_items or "").strip()
        if not txt or is_missing_value(txt):
            return []
        chunks = []
        for line in txt.splitlines():
            s = line.strip()
            if not s or s.startswith("==="):
                continue
            # 한 줄에 너무 긴 여러 문장이 이어진 경우 문장 단위로 분리
            if len(s) > 95 and ". " in s:
                chunks.extend(seg.strip() for seg in re.split(r"(?<=[.!?])\s+", s) if seg.strip())
            else:
                chunks.append(s)

    endings = [
        (r"하다고\s*하심\.?$", "함"),
        (r"하다고\s*합니다\.?$", "함"),
        (r"하다고\s*함\.?$", ""),
        (r"라고\s*하심\.?$", ""),
        (r"라고\s*합니다\.?$", ""),
        (r"라고\s*함\.?$", ""),
        (r"가능하다고\s*함\.?$", "가능"),
        (r"가능합니다\.?$", "가능"),
        (r"예정입니다\.?$", "예정"),
        (r"희망합니다\.?$", "희망"),
        (r"원하심\.?$", "희망"),
        (r"원합니다\.?$", "희망"),
        (r"필요합니다\.?$", "필요"),
        (r"있습니다\.?$", "있음"),
        (r"없습니다\.?$", "없음"),
        (r"입니다\.?$", ""),
        (r"습니다\.?$", ""),
    ]

    bullets: list[str] = []
    for ch in chunks:
        clean = re.sub(r"^[•·▪\-*]+\s*", "", ch).strip()
        if not clean or is_missing_value(clean):
            continue
        for pat, rep in endings:
            clean = re.sub(pat, rep, clean).strip()
        clean = clean.rstrip(" .")
        if clean and clean not in bullets:
            bullets.append(clean)
    return bullets


def _clean_item_no(val: str) -> str:
    """관리 매물번호 앞의 #, ## 기호와 공백을 제거합니다."""
    s = (val or "").strip()
    if not s or is_missing_value(s):
        return ""
    s = re.sub(r"^[#\s]+", "", s).strip()
    return s


def extract_internal_info_fallback(raw_text: str) -> dict[str, Any]:
    """기존 저장본이나 텍스트 메모에서 관리매물번호·임대인·임차인·비밀번호·고객상담·내부상담을 정규식으로 보조 추출합니다."""
    out: dict[str, Any] = {
        "관리_매물번호": "없음",
        "임대인_이름": "없음",
        "임대인_연락처": "없음",
        "임대인_통신사": "없음",
        "임차인_이름": "없음",
        "임차인_연락처": "없음",
        "물건_비밀번호": "없음",
        "고객상담_요약": [],
        "상담_내용": "없음",
    }
    text = (raw_text or "").strip()
    if not text:
        return out

    phone_pat = re.compile(r"01[016789][-\s.]?\d{3,4}[-\s.]?\d{4}|0\d{1,2}[-\s.]?\d{3,4}[-\s.]?\d{4}")
    telecom_pat = re.compile(r"(SKT|SK|KT|LGU\+|LG\s*U\+|LG|알뜰폰|유플러스)", re.IGNORECASE)

    customer_lines: list[str] = []
    consult_lines: list[str] = []
    active_block: Optional[str] = None  # "customer" | "general"

    customer_headers = (
        "고객상담",
        "고객 상담",
        "손님상담",
        "손님 상담",
        "문의고객",
        "고객문의",
        "브리핑내역",
        "브리핑 내역",
        "방문상담",
        "상담이력",
        "상담 이력",
        "상담내역",
        "상담 내역",
    )
    general_headers = (
        "상담내용",
        "상담 내용",
        "상담기록",
        "상담 기록",
        "통화내용",
        "통화 내용",
        "점주 인터뷰",
        "협의내용",
        "협의 내용",
    )

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if any(k in line for k in customer_headers):
            active_block = "customer"
            after = re.split(r"[:：]", line, maxsplit=1)
            if len(after) > 1 and after[1].strip():
                customer_lines.append(after[1].strip())
            continue

        if any(k in line for k in general_headers):
            active_block = "general"
            after = re.split(r"[:：]", line, maxsplit=1)
            if len(after) > 1 and after[1].strip():
                consult_lines.append(after[1].strip())
            continue

        if active_block:
            if line.startswith("===") or line.startswith("【") or (line.startswith("[") and line.endswith("]")):
                active_block = None
            else:
                if active_block == "customer":
                    customer_lines.append(line)
                else:
                    consult_lines.append(line)
                continue

        if any(k in line for k in ("관리 매물번호", "관리매물번호", "매물번호", "물건번호")):
            m_no = re.search(r"(?:관리\s*매물번호|매물번호|물건번호)\s*[:：]?\s*([#A-Za-z0-9가-힣_\-]+)", line)
            if m_no and out["관리_매물번호"] == "없음":
                cleaned_no = _clean_item_no(m_no.group(1))
                if cleaned_no:
                    out["관리_매물번호"] = cleaned_no

        if any(k in line for k in ("임대인", "매도인", "소유자", "집주인")):
            ph = phone_pat.search(line)
            if ph and out["임대인_연락처"] == "없음":
                out["임대인_연락처"] = ph.group(0)
            tc = telecom_pat.search(line)
            if tc and out["임대인_통신사"] == "없음":
                out["임대인_통신사"] = tc.group(1).upper()
            nm_m = re.search(r"(?:임대인|매도인|소유자|집주인)[^가-힣]*?(?:이름|성명)?\s*[:：]?\s*([가-힣]{2,4})", line)
            if nm_m and out["임대인_이름"] == "없음" and nm_m.group(1) not in ("정보", "연락처", "통신사", "미기재"):
                out["임대인_이름"] = nm_m.group(1)

        if any(k in line for k in ("임차인", "세입자", "점주")):
            ph = phone_pat.search(line)
            if ph and out["임차인_연락처"] == "없음":
                out["임차인_연락처"] = ph.group(0)
            nm_m = re.search(r"(?:임차인|세입자|점주)[^가-힣]*?(?:이름|성명)?\s*[:：]?\s*([가-힣]{2,4})", line)
            if nm_m and out["임차인_이름"] == "없음" and nm_m.group(1) not in ("정보", "연락처", "인터뷰", "미기재"):
                out["임차인_이름"] = nm_m.group(1)

        if any(k in line for k in ("비밀번호", "비번", "도어락", "현관문", "공동현관", "출입문", "키박스", "열쇠")):
            if out["물건_비밀번호"] == "없음":
                val = re.sub(r"^[•·\-\s]*", "", line)
                out["물건_비밀번호"] = val

    if customer_lines:
        out["고객상담_요약"] = _to_concise_consult_bullets(customer_lines)
    if consult_lines:
        out["상담_내용"] = "\n".join(consult_lines)
    return out


def render_internal_brokerage_card(
    parsed_result: Optional[dict[str, Any]],
    field_memo: str = "",
) -> None:
    """분석 화면 맨 하단에 사무소 내부 전용 정보(임대인·임차인·비밀번호·고객상담 요약·내부상담 요약)를 표시합니다."""
    ai_info = (parsed_result or {}).get("internal_info") or {}
    fb_info = extract_internal_info_fallback(field_memo)

    def _pick(key: str) -> str:
        for src in (ai_info, fb_info):
            v = str(src.get(key) or "").strip()
            if v and not is_missing_value(v):
                return v
        return ""

    item_no = _clean_item_no(_pick("관리_매물번호"))
    landlord_name = _pick("임대인_이름")
    landlord_phone = _pick("임대인_연락처")
    landlord_tel = _pick("임대인_통신사")
    tenant_name = _pick("임차인_이름")
    tenant_phone = _pick("임차인_연락처")
    door_pw = _pick("물건_비밀번호")

    raw_cust_bullets = ai_info.get("고객상담_요약") or fb_info.get("고객상담_요약") or []
    customer_bullets = _to_concise_consult_bullets(raw_cust_bullets)

    raw_consult = _pick("상담_내용")
    consult_bullets = [
        b for b in _to_concise_consult_bullets(raw_consult) if b not in customer_bullets
    ]

    has_any = any(
        (
            item_no,
            landlord_name,
            landlord_phone,
            landlord_tel,
            tenant_name,
            tenant_phone,
            door_pw,
            customer_bullets,
            consult_bullets,
        )
    )
    if not has_any:
        return

    st.divider()
    with st.container(border=True):
        h_c1, h_c2 = st.columns([2.2, 1.2], vertical_alignment="center")
        with h_c1:
            st.subheader("🔒 내부 중개 전용 정보 (관리매물번호·임대인·임차인·비밀번호·상담 요약)")
        with h_c2:
            st.badge("사무소 내부 전용 · 블로그/광고/고객제안서 자동 제외", color="red")

        info_rows: list[tuple[str, str]] = []
        if item_no:
            info_rows.append(("관리 매물번호", item_no))
        landlord_bits = [
            x
            for x in (
                f"성명: {landlord_name}" if landlord_name else "",
                f"연락처: {landlord_phone}" if landlord_phone else "",
                f"통신사: {landlord_tel}" if landlord_tel else "",
            )
            if x
        ]
        if landlord_bits:
            info_rows.append(("임대인(매도인) 정보", "  |  ".join(landlord_bits)))

        tenant_bits = [
            x
            for x in (
                f"성명: {tenant_name}" if tenant_name else "",
                f"연락처: {tenant_phone}" if tenant_phone else "",
            )
            if x
        ]
        if tenant_bits:
            info_rows.append(("임차인(점주) 정보", "  |  ".join(tenant_bits)))

        if door_pw:
            info_rows.append(("물건 비밀번호 / 출입", door_pw))

        if info_rows:
            st.dataframe(
                pd.DataFrame(info_rows, columns=["구분", "내부 확인 정보"]),
                hide_index=True,
                width="stretch",
                alt="내부 중개 전용 임대인·임차인·비밀번호 표",
            )

        if customer_bullets and consult_bullets:
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**🗣️ 고객 상담 핵심 요약**")
                st.info("\n".join(f"• {b}" for b in customer_bullets))
            with c_right:
                st.markdown("**📝 임대인·임차인 협의 및 참고 요약**")
                st.info("\n".join(f"• {b}" for b in consult_bullets))
        elif customer_bullets:
            st.markdown("**🗣️ 고객 상담 핵심 요약**")
            st.info("\n".join(f"• {b}" for b in customer_bullets))
        elif consult_bullets:
            st.markdown("**📝 상담 내용 및 내부 참고 요약**")
            st.info("\n".join(f"• {b}" for b in consult_bullets))


def render_raw_text_preview(raw_data: dict[str, Any], expanded: bool = False) -> None:
    """정제된 서류 원문 텍스트 미리보기를 표시합니다."""
    with st.expander("📄 추출된 서류 원문 텍스트 미리보기", expanded=expanded):
        preview_tabs = st.tabs(
            [
                f"중개대상물 HTML/TXT ({len(raw_data.get('html_text') or ''):,}자)",
                f"건축물대장 PDF ({raw_data.get('building_pages', 0)}p / {len(raw_data.get('building_pdf_text') or ''):,}자)",
                "토지이용계획확인서 PDF",
            ]
        )
        with preview_tabs[0]:
            if raw_data.get("html_text"):
                st.text_area(
                    "중개대상물정보 정제 본문",
                    value=raw_data["html_text"],
                    height=260,
                    disabled=True,
                    key="preview_html_text_area",
                )
            else:
                st.caption("중개대상물정보 파일 미첨부 (하단 입력 텍스트 + 건축물대장 PDF 기준 분석)")
        with preview_tabs[1]:
            st.text_area(
                "건축물대장 PDF 추출 본문",
                value=raw_data.get("building_pdf_text") or "",
                height=260,
                disabled=True,
                key="preview_building_pdf_area",
            )
        with preview_tabs[2]:
            if raw_data.get("land_pdf_text"):
                st.text_area(
                    "토지이용계획확인서 PDF 추출 본문",
                    value=raw_data["land_pdf_text"],
                    height=260,
                    disabled=True,
                    key="preview_land_pdf_area",
                )
            else:
                st.caption("토지이용계획확인서 PDF 미첨부 (PNU 자동 조회 적용)")


# -----------------------------------------------------------------------------
# 6. 인증 게이트 및 사이드바 (API 상태 + 저장/불러오기/삭제 보관함)
# -----------------------------------------------------------------------------
init_session_state()

app_password = get_secret("APP_PASSWORD", "")
gemini_api_key = get_secret("GEMINI_API_KEY", "")
kakao_api_key = get_secret("KAKAO_REST_API_KEY", "")
data_go_kr_key = get_secret("DATA_GO_KR_API_KEY", "")
vworld_api_key = get_secret("VWORLD_API_KEY", "")
supabase_url = get_secret("SUPABASE_URL", "")
supabase_key = get_secret("SUPABASE_KEY", "")

with st.sidebar:
    st.header("🔐 사무소 인증 및 보관함")

    if not st.session_state["authenticated"]:
        if not app_password:
            st.error("APP_PASSWORD가 설정되지 않았습니다. `.env` 또는 Secrets를 확인해 주세요.")
        else:
            with st.form("sidebar_login_form", clear_on_submit=True):
                pw_input = st.text_input(
                    "사무소 비밀번호",
                    type="password",
                    placeholder="비밀번호를 입력하세요",
                )
                login_submitted = st.form_submit_button("로그인", type="primary", width="stretch")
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

        # API 연동 상태 (간결하게)
        with st.expander("🔌 API 연동 상태", expanded=False):
            st.badge("GEMINI 연결됨" if gemini_api_key else "GEMINI 미입력", color="green" if gemini_api_key else "orange")
            st.badge("KAKAO 연결됨" if kakao_api_key else "KAKAO 미입력", color="green" if kakao_api_key else "orange")
            st.badge("DATA_GO_KR 연결됨" if data_go_kr_key else "DATA_GO_KR 미입력", color="green" if data_go_kr_key else "orange")

        # 저장된 분석 보관함 (저장 / 불러오기 / 삭제)
        st.divider()
        st.subheader("📂 저장된 매물 보관함")
        saved_rows, backend_mode = list_saved_analyses(supabase_url, supabase_key)
        if backend_mode == "supabase":
            st.badge(f"Supabase 클라우드 ({len(saved_rows)}건)", color="green")
        else:
            st.badge(f"로컬 보관함 ({len(saved_rows)}건)", color="blue")
            if supabase_url and supabase_key:
                with st.expander("☁️ Supabase 영구 저장 1회 설정 SQL"):
                    st.caption("Supabase SQL Editor에서 아래 SQL을 1회만 실행하면 클라우드 영구 저장으로 자동 전환됩니다.")
                    st.code(SUPABASE_CREATE_TABLE_SQL, language="sql")

        if saved_rows:
            option_labels = {
                row["id"]: f"{row.get('title', '매물')} [{str(row.get('created_at', ''))[:10]}]"
                for row in saved_rows
            }
            selected_id = st.selectbox(
                "저장된 매물 선택",
                options=list(option_labels.keys()),
                format_func=lambda rid: option_labels.get(rid, rid),
                label_visibility="collapsed",
                key="saved_record_selector",
            )
            sb_c1, sb_c2 = st.columns(2)
            with sb_c1:
                if st.button("📂 불러오기", width="stretch", key="load_saved_btn"):
                    rec, _ = load_analysis_record(selected_id, supabase_url, supabase_key)
                    if rec and rec.get("payload"):
                        p = rec["payload"]
                        if p.get("record_type") == "residential":
                            st.session_state["active_mode"] = "residential"
                            st.session_state["res_property_type"] = p.get("property_type") or "아파트"
                            st.session_state["res_deal_type"] = p.get("deal_type") or "매매"
                            st.session_state["res_complex_name"] = p.get("complex_name") or ""
                            st.session_state["res_features"] = p.get("features") or []
                            st.session_state["res_parsed_result"] = p.get("parsed_result")
                            st.session_state["res_stage2_result"] = p.get("stage2_result")
                            st.session_state["res_stage3_report"] = p.get("stage3_report")
                            st.session_state["res_blog_text"] = p.get("blog_text") or ""
                            st.session_state["res_naver_ad_text"] = p.get("naver_ad_text") or ""
                            st.session_state["res_daangn_text"] = p.get("daangn_text") or ""
                            st.session_state["res_daangn_body_len"] = int(p.get("daangn_body_len") or 0)
                            st.session_state["res_field_memo"] = p.get("field_memo") or ""
                            st.session_state["res_photo_bytes"] = None
                            st.session_state["res_record_id"] = rec.get("id")
                            st.session_state["res_extracted_raw"] = {
                                "field_memo": p.get("field_memo") or "",
                                "extracted_at": str(rec.get("created_at", ""))[:19],
                            }
                            st.session_state["res_status"] = "success"
                            st.session_state["res_message"] = f"📂 저장된 주거 매물을 불러왔습니다: {rec.get('title', '')}"
                            st.session_state["res_storage_notice"] = ""
                            st.session_state["res_stage3_error"] = ""
                            st.session_state["res_nonce"] += 1
                            st.rerun()
                        else:
                            st.session_state["active_mode"] = "commercial"
                            st.session_state["parsed_result"] = p.get("parsed_result")
                            st.session_state["cross_check_warnings"] = p.get("cross_check_warnings") or []
                            st.session_state["stage2_result"] = p.get("stage2_result")
                            st.session_state["stage3_report"] = p.get("stage3_report")
                            st.session_state["blog_text"] = p.get("blog_text") or ""
                            st.session_state["naver_ad_text"] = p.get("naver_ad_text") or ""
                            st.session_state["daangn_text"] = p.get("daangn_text") or ""
                            st.session_state["daangn_body_len"] = int(p.get("daangn_body_len") or 0)
                            st.session_state["field_memo"] = p.get("field_memo") or ""
                            st.session_state["site_checklist"] = p.get("site_checklist") or {
                                "micro_location": [],
                                "facilities": [],
                                "price_level": None,
                            }
                            st.session_state["uploader_reset_nonce"] += 1
                            st.session_state["proposal_photo_bytes"] = None
                            st.session_state["current_record_id"] = rec.get("id")
                            st.session_state["extracted_raw"] = {
                                "html_name": None,
                                "html_text": "",
                                "has_html_file": bool(p.get("has_html_file", False)),
                                "building_name": "저장본 불러오기",
                                "building_pdf_text": "",
                                "building_pages": 0,
                                "land_name": None,
                                "land_pdf_text": "",
                                "land_pages": 0,
                                "has_land_pdf": bool(p.get("has_land_pdf", False)),
                                "field_memo": p.get("field_memo") or "",
                                "extracted_at": str(rec.get("created_at", ""))[:19],
                            }
                            st.session_state["analysis_status"] = "success"
                            st.session_state["analysis_message"] = f"📂 저장된 상가 매물을 불러왔습니다: {rec.get('title', '')}"
                            st.session_state["storage_notice"] = ""
                            st.session_state["stage3_error"] = ""
                            st.rerun()
            with sb_c2:
                if st.button("🗑️ 삭제", width="stretch", key="delete_saved_btn"):
                    ok, _ = delete_analysis_record(selected_id, supabase_url, supabase_key)
                    if ok:
                        if st.session_state.get("current_record_id") == selected_id:
                            st.session_state["current_record_id"] = None
                        st.session_state["storage_notice"] = "🗑️ 선택한 저장 항목을 삭제했습니다."
                        st.rerun()
        else:
            st.caption("아직 저장된 매물이 없습니다. 분석 완료 후 '💾 분석 결과 저장'을 눌러 보관하세요.")

        st.divider()
        if st.button("🔄 새 물건 분석 (초기화)", width="stretch"):
            if st.session_state.get("active_mode") == "residential":
                reset_residential_state()
            else:
                reset_analysis_state()
            st.rerun()
        if st.button("🚪 로그아웃", width="stretch"):
            reset_analysis_state()
            reset_residential_state()
            st.session_state["authenticated"] = False
            st.rerun()


# -----------------------------------------------------------------------------
# 7. 메인 화면 (인증 전 비공개 · 상단 참좋은상권분석 / 참좋은주거분석 전환 바)
# -----------------------------------------------------------------------------
active_mode = st.session_state.get("active_mode", "commercial")

if not st.session_state["authenticated"]:
    st.title("🏢 참좋은상권분석 · 🏠 참좋은주거분석")
    if not app_password:
        st.error(
            "보안을 위해 `APP_PASSWORD`가 설정되지 않은 상태에서는 앱을 열 수 없습니다. "
            "Streamlit Cloud의 **Settings → Secrets** (또는 로컬 `.env`)에 `APP_PASSWORD`를 입력해 주세요."
        )
        st.stop()
    st.info(
        "참좋은부동산 소속공인중개사 전용 도구입니다. 사무소 비밀번호를 입력해 주세요."
    )
    with st.container(border=True):
        with st.form("main_login_form", clear_on_submit=True):
            main_pw = st.text_input(
                "사무소 비밀번호 입력",
                type="password",
                placeholder="사무소 공용 비밀번호를 입력하세요",
            )
            main_login_submitted = st.form_submit_button("🔐 인증하고 분석기 열기", type="primary")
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

hdr_c1, hdr_c2 = st.columns([1.7, 1.3], vertical_alignment="center")
with hdr_c1:
    st.title("🏢 참좋은상권분석" if active_mode == "commercial" else "🏠 참좋은주거분석")
with hdr_c2:
    m_c1, m_c2 = st.columns(2)
    with m_c1:
        if st.button(
            "🏢 참좋은상권분석",
            type="primary" if active_mode == "commercial" else "secondary",
            width="stretch",
            key="switch_mode_commercial",
        ):
            st.session_state["active_mode"] = "commercial"
            st.rerun()
    with m_c2:
        if st.button(
            "🏠 참좋은주거분석",
            type="primary" if active_mode == "residential" else "secondary",
            width="stretch",
            key="switch_mode_residential",
        ):
            st.session_state["active_mode"] = "residential"
            st.rerun()

if active_mode == "residential":
    render_residential_mode(
        get_secret=get_secret,
        decode_html_bytes=decode_html_bytes,
        clean_invisible_chars=clean_invisible_chars,
        extract_clean_html_text=extract_clean_html_text,
        extract_pdf_text=extract_pdf_text,
        extract_structured_data_with_gemini=extract_structured_data_with_gemini,
        is_missing_value=is_missing_value,
        build_all_outputs_zip=_build_all_outputs_zip,
        trigger_multi_file_download=render_direct_multi_download_button,
        render_direct_folder_save_widget=render_direct_folder_save_widget,
        render_internal_brokerage_card=render_internal_brokerage_card,
        gemini_model_name=GEMINI_MODEL_NAME,
    )
    st.stop()

st.caption(
    "서류·입지·상권·500m 배후세대·교통·인구 통합 분석 → ASDIE 3종 원고(블로그/네이버광고/당근광고) + 카톡용 1장 고객제안서(JPG/PDF)"
)

if st.session_state["cross_check_warnings"]:
    warning_lines = ["🚨 **서류 교차 검증 불일치 경고 (중개대상물 HTML vs 건축물대장 실제 내용)**"]
    for warn in st.session_state["cross_check_warnings"]:
        warning_lines.append(
            f"- **{warn['항목']}** | 표기: `{warn['HTML 표기']}` ↔ 건축물대장 실제: `{warn['건축물대장 실제']}` ({warn['사유']})"
        )
    st.error("\n".join(warning_lines))

# -----------------------------------------------------------------------------
# 8. 서류·사진 업로드 및 매물/현장 메모 입력 UI
# -----------------------------------------------------------------------------
nonce = st.session_state["uploader_reset_nonce"]

with st.container(border=True):
    st.subheader("서류·사진 업로드 및 매물 조건·현장 메모 입력")

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        html_file = st.file_uploader(
            "파일 1 (선택): 중개대상물정보 (.html/.txt)",
            type=["html", "htm", "txt"],
            key=f"upload_html_{nonce}",
        )
        st.caption("미첨부 시 아래 텍스트/매물장요약을 사용합니다.")
    with col2:
        building_pdf_file = st.file_uploader(
            "파일 2 (필수): 건축물대장 PDF (.pdf)",
            type=["pdf"],
            key=f"upload_building_pdf_{nonce}",
        )
        st.caption("표제부/전유부 PDF 1개만 있어도 실행됩니다.")
    with col3:
        land_pdf_file = st.file_uploader(
            "파일 3 (선택): 토지이용계획 PDF (.pdf)",
            type=["pdf"],
            key=f"upload_land_pdf_{nonce}",
        )
        st.caption("미첨부 시 PNU로 자동 조회합니다.")
    with col4:
        summary_txt_file = st.file_uploader(
            "파일 4 (선택): 매물장요약 (.txt)",
            type=["txt"],
            key=f"upload_summary_txt_{nonce}",
        )
        st.caption("등록대장·임대인·상담내역 텍스트 파일 첨부")
    with col5:
        photo_file = st.file_uploader(
            "파일 5 (선택): 매물 대표 사진 (.jpg/.png)",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"upload_photo_{nonce}",
        )
        st.caption("첨부 시 카톡용 1장 고객제안서에 삽입됩니다.")

    saved_checklist = st.session_state.get("site_checklist") or {}
    pill_c1, pill_c2 = st.columns(2)
    with pill_c1:
        micro_loc_selected = st.pills(
            "현장 미세입지 체크 (선택 · 복수 가능)",
            options=["대로변", "코너(양면 노출)", "횡단보도 앞", "퇴근 동선", "전면 5m↑", "이면도로"],
            selection_mode="multi",
            default=saved_checklist.get("micro_location") or [],
            key=f"pills_micro_{nonce}",
        )
    with pill_c2:
        fac_selected = st.pills(
            "핵심 설비·조건 체크 (선택 · 복수 가능)",
            options=["배기 덕트", "도시가스", "전기 15kW↑", "내부 화장실", "주차 용이", "무권리"],
            selection_mode="multi",
            default=saved_checklist.get("facilities") or [],
            key=f"pills_fac_{nonce}",
        )
    price_selected = st.pills(
        "주변 시세 대비 임대료 수준 (선택 · 1개)",
        options=["주변 대비 저렴", "적정 시세", "프리미엄 입지"],
        selection_mode="single",
        default=saved_checklist.get("price_level"),
        key=f"pills_price_{nonce}",
    )

    field_memo_input = st.text_area(
        "매물 조건 · 현장 메모 · 점주 인터뷰 내용 (HTML 미첨부 시 여기에 임대조건·면적 등을 입력하세요)",
        value=st.session_state["field_memo"],
        height=130,
        placeholder=(
            "예) 전용 49.5㎡, 1층/5층, 보증금 3,000만원 / 월세 180만원 / 관리비 15만원 / 권리금 없음, 주차 8대\n"
            "전면 폭 6m, 코너 자리, 현재 카페 운영 중, 주방 덕트 설치 가능..."
        ),
        key=f"field_memo_widget_{nonce}",
    )

    run_integrated = st.button(
        "🚀 통합 분석 실행",
        type="primary",
        width="stretch",
        help="서류 추출·입지/상권/배후 API·ASDIE 3종 텍스트·카톡 1장 고객제안서까지 한 번에 자동 생성합니다.",
    )


# -----------------------------------------------------------------------------
# 9. 원클릭 통합 분석 실행
# -----------------------------------------------------------------------------
if run_integrated:
    current_checklist: dict[str, Any] = {
        "micro_location": list(micro_loc_selected or []),
        "facilities": list(fac_selected or []),
        "price_level": price_selected,
    }
    st.session_state["field_memo"] = field_memo_input
    st.session_state["site_checklist"] = current_checklist

    if building_pdf_file is None:
        st.warning("필수 서류가 누락되었습니다: 파일 2 (건축물대장 표제부/전유부 PDF)")
    else:
        if photo_file is not None:
            st.session_state["proposal_photo_bytes"] = photo_file.getvalue()

        with st.status("통합 분석을 실행하고 있습니다...", expanded=True) as status_box:
            # [Step 1] 원문 텍스트 정제 및 추출
            status_box.write("1/4 단계: 서류 텍스트 정제 및 PDF 추출 중...")
            try:
                html_text = ""
                has_html_file = html_file is not None
                if html_file is not None:
                    if html_file.name.lower().endswith(".txt"):
                        html_text = clean_invisible_chars(decode_html_bytes(html_file.getvalue()))
                    else:
                        html_text = extract_clean_html_text(html_file.getvalue())

                building_pdf_text, building_pages = extract_pdf_text(building_pdf_file.getvalue())
                land_pdf_text = ""
                land_pages = 0
                if land_pdf_file is not None:
                    land_pdf_text, land_pages = extract_pdf_text(land_pdf_file.getvalue())

                summary_txt = ""
                if summary_txt_file is not None:
                    summary_txt = clean_invisible_chars(decode_html_bytes(summary_txt_file.getvalue()))

                combined_memo = "\n\n".join(
                    part
                    for part in (
                        f"[매물장요약 파일]\n{summary_txt}" if summary_txt else "",
                        field_memo_input.strip(),
                    )
                    if part
                )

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
                    "summary_name": summary_txt_file.name if summary_txt_file is not None else None,
                    "field_memo": combined_memo,
                    "extracted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
            except Exception as exc:
                status_box.update(label="서류 읽기 오류", state="error")
                st.session_state["analysis_status"] = "error"
                st.session_state["analysis_message"] = f"서류 파일 읽기 오류: {exc}"
                st.rerun()

            raw_now = st.session_state["extracted_raw"]
            current_gemini_key = get_secret("GEMINI_API_KEY", "")
            if not current_gemini_key:
                status_box.update(label="GEMINI_API_KEY 미입력 — 원문 미리보기 모드", state="complete")
                st.session_state["analysis_status"] = "no_api_key"
                st.session_state["analysis_message"] = (
                    "`GEMINI_API_KEY`가 설정되지 않았습니다. 아래 원문 텍스트 미리보기를 먼저 확인해 주세요."
                )
                st.rerun()

            # [Step 2] 1단계 서류 구조화 추출 & 교차 검증 (flash-lite 고속 추출)
            status_box.write("2/4 단계: Gemini 고속 서류 구조화 추출 및 교차 검증 중...")
            try:
                result = extract_structured_data_with_gemini(
                    api_key=current_gemini_key,
                    html_text=raw_now["html_text"],
                    building_pdf_text=raw_now["building_pdf_text"],
                    land_pdf_text=raw_now["land_pdf_text"] if raw_now["has_land_pdf"] else None,
                    field_memo=raw_now["field_memo"],
                    building_pdf_bytes=building_pdf_file.getvalue(),
                    land_pdf_bytes=land_pdf_file.getvalue() if land_pdf_file is not None else None,
                )
                warnings = build_cross_check_warnings(
                    result, has_html_file=raw_now.get("has_html_file", False)
                )
                parsed_dict = result.model_dump()
            except Exception as exc:
                status_box.update(label="1단계 AI 서류 추출 오류", state="error")
                st.session_state["analysis_status"] = "error"
                st.session_state["analysis_message"] = f"Gemini 서류 추출 오류: {exc}"
                st.rerun()

            # [Step 3] 2·4단계 외부 API 일괄 조회 (카카오 + 상권 300/500/1000m + 500m 주거세대수 + 버스 + 행정동·연령별 인구 + 앵커 브랜드 + PNU 토지이용)
            status_box.write(
                "3/4 단계: 입지·상권(300m·500m·1,000m)·500m 주거 세대수·버스·연령대 인구·앵커 브랜드·토지이용 API 조회 중..."
            )
            ledger_info = parsed_dict["building_ledger"]
            html_info_dict = parsed_dict["html_info"]
            stage2_res = cached_stage2_external_analysis(
                jibun_address=ledger_info.get("지번주소", ""),
                road_address=ledger_info.get("도로명주소", ""),
                html_location=html_info_dict.get("소재지", ""),
                pnu_19=ledger_info.get("고유번호_PNU", ""),
                has_land_pdf=raw_now["has_land_pdf"],
                _kakao_api_key=get_secret("KAKAO_REST_API_KEY", ""),
                _data_go_kr_key=get_secret("DATA_GO_KR_API_KEY", ""),
                _vworld_api_key=get_secret("VWORLD_API_KEY", ""),
            )

            # 스캔 PDF 등으로 건축물대장 항목이 '미기재'로 남은 경우 카카오 좌표 + 건축HUB 표제부 API로 자동 보완
            geo_res = (stage2_res or {}).get("geocode") or {}
            bld_auto_info = ((stage2_res or {}).get("building_info_auto") or {}).get("info") or {}
            backfill_pairs = [
                ("지번주소", [bld_auto_info.get("지번주소"), geo_res.get("jibun_address"), html_info_dict.get("소재지")]),
                ("도로명주소", [bld_auto_info.get("도로명주소"), geo_res.get("road_address")]),
                ("고유번호_PNU", [bld_auto_info.get("고유번호_PNU"), geo_res.get("derived_pnu")]),
                ("실제_건축물용도", [bld_auto_info.get("실제_건축물용도"), html_info_dict.get("표기된_건축물용도")]),
                ("사용승인일", [bld_auto_info.get("사용승인일"), html_info_dict.get("사용승인일")]),
                ("주구조", [bld_auto_info.get("주구조")]),
            ]
            for fld, cands in backfill_pairs:
                if is_missing_value(str(ledger_info.get(fld) or "")):
                    for cand in cands:
                        if cand and not is_missing_value(str(cand)):
                            ledger_info[fld] = str(cand).strip()
                            break

            # [Step 4] AI 종합 리포트 + ASDIE 3종 텍스트(블로그/네이버광고/당근광고) 생성
            status_box.write(
                f"4/4 단계: Gemini ({GEMINI_MODEL_NAME}) 종합 상권분석 & 3종 텍스트·고객제안서 생성 중..."
            )
            stage3_report_dict: Optional[dict[str, Any]] = None
            blog_str = ""
            naver_ad_str = ""
            daangn_str = ""
            daangn_len = 0
            stage3_err = ""
            try:
                stage3_report_dict = generate_stage3_ai_report(
                    api_key=current_gemini_key,
                    parsed_result=parsed_dict,
                    cross_check_warnings=warnings,
                    stage2_result=stage2_res,
                    field_memo=raw_now["field_memo"],
                    site_checklist=current_checklist,
                )
                blog_str = build_naver_blog_text(
                    parsed_dict, warnings, stage2_res, stage3_report_dict, raw_now["field_memo"]
                )
                naver_ad_str = build_naver_ad_text(
                    parsed_dict, warnings, stage2_res, stage3_report_dict, raw_now["field_memo"]
                )
                daangn_str, daangn_len = build_daangn_ad_text(
                    parsed_dict, stage2_res, stage3_report_dict, raw_now["field_memo"]
                )
            except Exception as exc:
                stage3_err = str(exc)

            st.session_state["parsed_result"] = parsed_dict
            st.session_state["cross_check_warnings"] = warnings
            st.session_state["stage2_result"] = stage2_res
            st.session_state["stage3_report"] = stage3_report_dict
            st.session_state["blog_text"] = blog_str
            st.session_state["naver_ad_text"] = naver_ad_str
            st.session_state["daangn_text"] = daangn_str
            st.session_state["daangn_body_len"] = daangn_len
            st.session_state["stage3_error"] = stage3_err
            st.session_state["current_record_id"] = None
            st.session_state["storage_notice"] = ""
            st.session_state["analysis_status"] = "success"
            st.session_state["analysis_message"] = (
                f"통합 분석 및 3종 원고·고객제안서 생성이 완료되었습니다. ({raw_now['extracted_at']})"
                if not stage3_err
                else f"서류·API 분석은 완료되었으나 AI 원고 생성 중 오류가 발생했습니다. ({raw_now['extracted_at']})"
            )
            status_box.update(label="통합 분석 완료!", state="complete")
            st.rerun()


# -----------------------------------------------------------------------------
# 10. 분석 결과 표시 영역
# -----------------------------------------------------------------------------
status = st.session_state["analysis_status"]
raw_data = st.session_state["extracted_raw"]
parsed_result = st.session_state["parsed_result"]
stage2_result = st.session_state["stage2_result"]
stage3_report = st.session_state["stage3_report"]

if status == "no_api_key" and raw_data:
    st.warning(st.session_state["analysis_message"])
    render_raw_text_preview(raw_data, expanded=True)

elif status == "error":
    st.error(st.session_state["analysis_message"])
    if raw_data:
        render_raw_text_preview(raw_data, expanded=True)

elif status == "success" and parsed_result and raw_data:
    st.success(st.session_state["analysis_message"])

    if not raw_data.get("has_html_file", True):
        st.caption("ℹ️ 중개대상물정보 파일 미첨부 모드 — 건축물대장 PDF + 하단 입력 텍스트 기준으로 분석했습니다.")
    elif not st.session_state["cross_check_warnings"]:
        st.caption("✅ 서류 교차 검증 일치 — HTML과 건축물대장의 건축물용도 및 사용승인일이 일치합니다.")

    render_core_kpi_and_data_panel(
        parsed_result,
        has_land_pdf=raw_data.get("has_land_pdf", False),
        stage2_result=stage2_result,
    )

    render_outputs_and_proposal(
        parsed_result=parsed_result,
        cross_check_warnings=st.session_state["cross_check_warnings"],
        stage2_result=stage2_result,
        report=stage3_report,
        blog_text=st.session_state["blog_text"],
        naver_ad_text=st.session_state["naver_ad_text"],
        daangn_text=st.session_state["daangn_text"],
        daangn_body_len=st.session_state["daangn_body_len"],
        stage3_error=st.session_state["stage3_error"],
        field_memo=raw_data.get("field_memo", ""),
        has_html_file=raw_data.get("has_html_file", False),
        has_land_pdf=raw_data.get("has_land_pdf", False),
        current_gemini_key=gemini_api_key,
        supabase_url=supabase_url,
        supabase_key=supabase_key,
        site_checklist=st.session_state.get("site_checklist"),
    )

    if raw_data.get("building_pdf_text") or raw_data.get("html_text"):
        render_raw_text_preview(raw_data, expanded=False)

    render_internal_brokerage_card(
        parsed_result=parsed_result,
        field_memo=raw_data.get("field_memo", ""),
    )
