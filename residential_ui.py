from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Callable, Optional

import pandas as pd
import streamlit as st

from residential_api_service import run_residential_external_analysis
from residential_report_service import (
    build_residential_blog_text,
    build_residential_daangn_ad_text,
    build_residential_naver_ad_text,
    generate_residential_ai_report,
    generate_residential_proposal_files,
)
from storage_service import save_analysis_record


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def cached_residential_external_analysis(
    property_type: str,
    deal_type: str,
    jibun_address: str,
    road_address: str,
    html_location: str,
    pnu_19: str,
    complex_name: str,
    area_sqm: float,
    has_land_pdf: bool,
    _kakao_api_key: str,
    _data_go_kr_key: str,
    _vworld_api_key: str,
) -> dict[str, Any]:
    return run_residential_external_analysis(
        kakao_api_key=_kakao_api_key,
        data_go_kr_key=_data_go_kr_key,
        property_type=property_type,
        deal_type=deal_type,
        jibun_address=jibun_address,
        road_address=road_address,
        html_location=html_location,
        pnu_19=pnu_19,
        complex_name=complex_name,
        area_sqm=area_sqm,
        has_land_pdf=has_land_pdf,
        vworld_api_key=_vworld_api_key,
    )


def init_residential_session_state() -> None:
    defaults: dict[str, Any] = {
        "res_property_type": "아파트",
        "res_deal_type": "매매",
        "res_complex_name": "",
        "res_features": [],
        "res_field_memo": "",
        "res_extracted_raw": None,
        "res_parsed_result": None,
        "res_stage2_result": None,
        "res_stage3_report": None,
        "res_stage3_error": "",
        "res_blog_text": "",
        "res_naver_ad_text": "",
        "res_daangn_text": "",
        "res_daangn_body_len": 0,
        "res_photo_bytes": None,
        "res_record_id": None,
        "res_storage_notice": "",
        "res_status": None,
        "res_message": "",
        "res_nonce": 0,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def reset_residential_state() -> None:
    st.session_state["res_property_type"] = "아파트"
    st.session_state["res_deal_type"] = "매매"
    st.session_state["res_complex_name"] = ""
    st.session_state["res_features"] = []
    st.session_state["res_field_memo"] = ""
    st.session_state["res_extracted_raw"] = None
    st.session_state["res_parsed_result"] = None
    st.session_state["res_stage2_result"] = None
    st.session_state["res_stage3_report"] = None
    st.session_state["res_stage3_error"] = ""
    st.session_state["res_blog_text"] = ""
    st.session_state["res_naver_ad_text"] = ""
    st.session_state["res_daangn_text"] = ""
    st.session_state["res_daangn_body_len"] = 0
    st.session_state["res_photo_bytes"] = None
    st.session_state["res_record_id"] = None
    st.session_state["res_storage_notice"] = ""
    st.session_state["res_status"] = None
    st.session_state["res_message"] = ""
    st.session_state["res_nonce"] += 1


def _parse_area_number(text: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)", str(text or ""))
    return float(m.group(1)) if m else 0.0


def _make_kv_df(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["항목", "내용"])


def render_residential_mode(
    *,
    get_secret: Callable[[str, str], str],
    decode_html_bytes: Callable[[bytes], str],
    clean_invisible_chars: Callable[[str], str],
    extract_clean_html_text: Callable[[bytes], str],
    extract_pdf_text: Callable[[bytes], tuple[str, int]],
    extract_structured_data_with_gemini: Callable[..., Any],
    is_missing_value: Callable[[str], bool],
    build_all_outputs_zip: Callable[[str, str, str, bytes, bytes], bytes],
    trigger_multi_file_download: Optional[Callable[[list[tuple[str, bytes, str]]], None]] = None,
    render_direct_folder_save_widget: Optional[Callable[[list[tuple[str, bytes, str]], str], None]] = None,
    render_internal_brokerage_card: Optional[Callable[[Optional[dict[str, Any]], str], None]] = None,
    gemini_model_name: str = "gemini-3.5-flash",
) -> None:
    """🏠 참좋은주거분석 전체 UI와 실행 파이프라인을 렌더링합니다."""
    init_residential_session_state()

    gemini_key = get_secret("GEMINI_API_KEY", "")
    kakao_key = get_secret("KAKAO_REST_API_KEY", "")
    data_go_kr_key = get_secret("DATA_GO_KR_API_KEY", "")
    vworld_key = get_secret("VWORLD_API_KEY", "")
    supabase_url = get_secret("SUPABASE_URL", "")
    supabase_key = get_secret("SUPABASE_KEY", "")

    st.caption(
        "아파트 · 오피스텔 · 빌라(연립·다세대) · 단독/다가구/상가주택 — 학군(초품아)·교통·생활권·국토부 실거래가 통합 분석 → ASDIE 3종 원고 + 카톡 1장 고객제안서"
    )

    nonce = st.session_state["res_nonce"]

    # 1. 업로드 및 주거 조건 입력 카드
    with st.container(border=True):
        st.subheader("주거 서류·사진 업로드 및 매물 조건 입력")

        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            html_file = st.file_uploader(
                "파일 1 (선택): 매물정보 (.html/.txt)",
                type=["html", "htm", "txt"],
                key=f"res_upload_html_{nonce}",
            )
            st.caption("미첨부 시 아래 입력 텍스트/매물장요약을 사용합니다.")
        with col2:
            building_pdf_file = st.file_uploader(
                "파일 2 (필수): 건축물대장 PDF (.pdf)",
                type=["pdf"],
                key=f"res_upload_bld_{nonce}",
            )
            st.caption("스캔 PDF도 AI가 자동으로 판독합니다.")
        with col3:
            land_pdf_file = st.file_uploader(
                "파일 3 (선택): 토지이용계획 PDF (.pdf)",
                type=["pdf"],
                key=f"res_upload_land_{nonce}",
            )
            st.caption("미첨부 시 PNU로 자동 조회합니다.")
        with col4:
            summary_txt_file = st.file_uploader(
                "파일 4 (선택): 매물장요약 (.txt)",
                type=["txt"],
                key=f"res_upload_summary_{nonce}",
            )
            st.caption("등록대장·임대인·상담내역 텍스트 파일 첨부")
        with col5:
            photo_file = st.file_uploader(
                "파일 5 (선택): 매물 대표 사진 (.jpg/.png)",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"res_upload_photo_{nonce}",
            )
            st.caption("첨부 시 카톡용 1장 고객제안서에 삽입됩니다.")

        p_c1, p_c2, p_c3 = st.columns([1.4, 0.9, 1.0])
        with p_c1:
            prop_type_sel = st.pills(
                "주거 유형 (필수 · 1개)",
                options=["아파트", "오피스텔", "빌라(연립·다세대)", "단독·다가구·상가주택"],
                selection_mode="single",
                default=st.session_state["res_property_type"],
                key=f"res_pills_type_{nonce}",
            )
        with p_c2:
            deal_type_sel = st.pills(
                "거래 유형 (필수 · 1개)",
                options=["매매", "전세", "월세"],
                selection_mode="single",
                default=st.session_state["res_deal_type"],
                key=f"res_pills_deal_{nonce}",
            )
        with p_c3:
            complex_input = st.text_input(
                "단지명 / 건물명 (선택 · 실거래 매칭용)",
                value=st.session_state["res_complex_name"],
                placeholder="예) 사상역 두산위브",
                key=f"res_complex_widget_{nonce}",
            )

        feat_sel = st.pills(
            "현장 주거 특징 체크 (선택 · 복수 가능)",
            options=[
                "남향·채광우수",
                "올수리·리모델링",
                "풀옵션",
                "즉시입주",
                "초품아",
                "전세대출 가능",
                "엘리베이터",
                "주차 편리",
                "반려동물 가능",
            ],
            selection_mode="multi",
            default=st.session_state["res_features"],
            key=f"res_pills_feat_{nonce}",
        )

        memo_input = st.text_area(
            "매물 조건 · 현장 메모 · 임대현황 (HTML 미첨부 시 가격·면적·방/욕실·향 등을 입력하세요)",
            value=st.session_state["res_field_memo"],
            height=125,
            placeholder=(
                "예) 매매가 3억 2,000만원, 전용 84.95㎡ / 공급 109.12㎡, 12층/20층, 방3 욕실2, 남동향, 관리비 월 18만원\n"
                "(단독·다가구·상가주택인 경우 층별 보증금·월세 임대현황을 적으시면 수익률도 함께 분석합니다.)"
            ),
            key=f"res_memo_widget_{nonce}",
        )

        run_res = st.button(
            "🚀 주거 통합 분석 실행",
            type="primary",
            width="stretch",
            help="건축물대장 추출·학군/초품아·생활인프라·국토부 실거래가·ASDIE 3종 텍스트·카톡 1장 고객제안서까지 한 번에 생성합니다.",
            key="run_res_integrated_btn",
        )

    # 2. 실행 파이프라인
    if run_res:
        prop_type = prop_type_sel or "아파트"
        deal_type = deal_type_sel or "매매"
        st.session_state["res_property_type"] = prop_type
        st.session_state["res_deal_type"] = deal_type
        st.session_state["res_complex_name"] = complex_input.strip()
        st.session_state["res_features"] = list(feat_sel or [])
        st.session_state["res_field_memo"] = memo_input

        if building_pdf_file is None:
            st.warning("필수 서류가 누락되었습니다: 파일 2 (건축물대장 PDF)")
        elif not gemini_key:
            st.error("`GEMINI_API_KEY`가 설정되어 있지 않습니다.")
        else:
            if photo_file is not None:
                st.session_state["res_photo_bytes"] = photo_file.getvalue()

            with st.status("주거 통합 분석을 실행하고 있습니다...", expanded=True) as status_box:
                status_box.write("1/4 단계: 서류 텍스트 정제 및 PDF 추출 중...")
                try:
                    html_text = ""
                    has_html_file = html_file is not None
                    if html_file is not None:
                        if html_file.name.lower().endswith(".txt"):
                            html_text = clean_invisible_chars(decode_html_bytes(html_file.getvalue()))
                        else:
                            html_text = extract_clean_html_text(html_file.getvalue())

                    bld_text, bld_pages = extract_pdf_text(building_pdf_file.getvalue())
                    land_text, land_pages = ("", 0)
                    if land_pdf_file is not None:
                        land_text, land_pages = extract_pdf_text(land_pdf_file.getvalue())

                    summary_txt = ""
                    if summary_txt_file is not None:
                        summary_txt = clean_invisible_chars(decode_html_bytes(summary_txt_file.getvalue()))

                    combined_memo = "\n\n".join(
                        part
                        for part in (
                            f"[매물장요약 파일]\n{summary_txt}" if summary_txt else "",
                            memo_input.strip(),
                        )
                        if part
                    )

                    raw_now = {
                        "has_html_file": has_html_file,
                        "has_land_pdf": land_pdf_file is not None,
                        "building_pages": bld_pages,
                        "land_pages": land_pages,
                        "summary_name": summary_txt_file.name if summary_txt_file is not None else None,
                        "field_memo": combined_memo,
                        "extracted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    st.session_state["res_extracted_raw"] = raw_now
                except Exception as exc:
                    status_box.update(label="서류 읽기 오류", state="error")
                    st.session_state["res_status"] = "error"
                    st.session_state["res_message"] = f"서류 파일 읽기 오류: {exc}"
                    st.rerun()

                status_box.write("2/4 단계: Gemini 고속 서류 구조화 추출 중...")
                try:
                    result = extract_structured_data_with_gemini(
                        api_key=gemini_key,
                        html_text=html_text,
                        building_pdf_text=bld_text,
                        land_pdf_text=land_text if land_pdf_file is not None else None,
                        field_memo=f"[주거유형: {prop_type} / 거래유형: {deal_type} / 단지명: {complex_input.strip()}]\n{raw_now['field_memo']}",
                        building_pdf_bytes=building_pdf_file.getvalue(),
                        land_pdf_bytes=land_pdf_file.getvalue() if land_pdf_file is not None else None,
                    )
                    parsed_dict = result.model_dump()
                except Exception as exc:
                    status_box.update(label="서류 추출 오류", state="error")
                    st.session_state["res_status"] = "error"
                    st.session_state["res_message"] = f"Gemini 서류 추출 오류: {exc}"
                    st.rerun()

                status_box.write(
                    "3/4 단계: 학군(초품아)·생활인프라·버스·연령대 인구·건축HUB 주차/세대·국토부 실거래가 병렬 조회 중..."
                )
                ledger_info = parsed_dict["building_ledger"]
                html_info_dict = parsed_dict["html_info"]
                area_num = _parse_area_number(html_info_dict.get("전용면적", ""))
                stage2_res = cached_residential_external_analysis(
                    property_type=prop_type,
                    deal_type=deal_type,
                    jibun_address=ledger_info.get("지번주소", ""),
                    road_address=ledger_info.get("도로명주소", ""),
                    html_location=html_info_dict.get("소재지", ""),
                    pnu_19=ledger_info.get("고유번호_PNU", ""),
                    complex_name=complex_input.strip(),
                    area_sqm=area_num,
                    has_land_pdf=land_pdf_file is not None,
                    _kakao_api_key=kakao_key,
                    _data_go_kr_key=data_go_kr_key,
                    _vworld_api_key=vworld_key,
                )

                # 스캔 PDF 등으로 미기재 항목 자동 보완
                geo_res = (stage2_res or {}).get("geocode") or {}
                bld_auto = ((stage2_res or {}).get("building_info_auto") or {}).get("info") or {}
                specs_auto = ((stage2_res or {}).get("building_specs") or {}).get("specs") or {}
                for fld, cands in [
                    ("지번주소", [specs_auto.get("지번주소"), bld_auto.get("지번주소"), geo_res.get("jibun_address"), html_info_dict.get("소재지")]),
                    ("도로명주소", [specs_auto.get("도로명주소"), bld_auto.get("도로명주소"), geo_res.get("road_address")]),
                    ("고유번호_PNU", [bld_auto.get("고유번호_PNU"), geo_res.get("derived_pnu")]),
                    ("실제_건축물용도", [specs_auto.get("주용도"), bld_auto.get("실제_건축물용도"), html_info_dict.get("표기된_건축물용도")]),
                    ("사용승인일", [specs_auto.get("사용승인일"), bld_auto.get("사용승인일"), html_info_dict.get("사용승인일")]),
                    ("주구조", [specs_auto.get("주구조"), bld_auto.get("주구조")]),
                ]:
                    if is_missing_value(str(ledger_info.get(fld) or "")):
                        for cand in cands:
                            if cand and not is_missing_value(str(cand)):
                                ledger_info[fld] = str(cand).strip()
                                break

                status_box.write(f"4/4 단계: Gemini ({gemini_model_name}) 주거 분석 & 3종 원고·고객제안서 생성 중...")
                res_checklist = {
                    "property_type": prop_type,
                    "deal_type": deal_type,
                    "complex_name": complex_input.strip(),
                    "features": list(feat_sel or []),
                }
                report_dict: Optional[dict[str, Any]] = None
                b_txt, n_txt, d_txt, d_len, s3_err = "", "", "", 0, ""
                try:
                    report_dict = generate_residential_ai_report(
                        api_key=gemini_key,
                        property_type=prop_type,
                        deal_type=deal_type,
                        parsed_result=parsed_dict,
                        stage2_result=stage2_res,
                        field_memo=memo_input.strip(),
                        res_checklist=res_checklist,
                    )
                    b_txt = build_residential_blog_text(
                        prop_type, deal_type, parsed_dict, stage2_res, report_dict, raw_now["field_memo"]
                    )
                    n_txt = build_residential_naver_ad_text(
                        prop_type, deal_type, parsed_dict, stage2_res, report_dict, raw_now["field_memo"]
                    )
                    d_txt, d_len = build_residential_daangn_ad_text(
                        prop_type, deal_type, parsed_dict, stage2_res, report_dict, raw_now["field_memo"]
                    )
                except Exception as exc:
                    s3_err = str(exc)

                st.session_state["res_parsed_result"] = parsed_dict
                st.session_state["res_stage2_result"] = stage2_res
                st.session_state["res_stage3_report"] = report_dict
                st.session_state["res_blog_text"] = b_txt
                st.session_state["res_naver_ad_text"] = n_txt
                st.session_state["res_daangn_text"] = d_txt
                st.session_state["res_daangn_body_len"] = d_len
                st.session_state["res_stage3_error"] = s3_err
                st.session_state["res_record_id"] = None
                st.session_state["res_storage_notice"] = ""
                st.session_state["res_status"] = "success"
                st.session_state["res_message"] = (
                    f"주거 통합 분석 및 3종 원고·고객제안서 생성이 완료되었습니다. ({raw_now['extracted_at']})"
                    if not s3_err
                    else f"서류·API 조회는 완료되었으나 AI 원고 생성 중 오류가 발생했습니다. ({raw_now['extracted_at']})"
                )
                status_box.update(label="주거 통합 분석 완료!", state="complete")
                st.rerun()

    # 3. 결과 렌더링 영역
    status = st.session_state["res_status"]
    if status == "error":
        st.error(st.session_state["res_message"])
        return

    parsed = st.session_state["res_parsed_result"]
    s2 = st.session_state["res_stage2_result"] or {}
    report = st.session_state["res_stage3_report"]
    if status != "success" or not parsed:
        return

    st.success(st.session_state["res_message"])

    prop_type = st.session_state["res_property_type"]
    deal_type = st.session_state["res_deal_type"]
    h = parsed.get("html_info") or {}
    l = parsed.get("building_ledger") or {}
    specs = (s2.get("building_specs") or {}).get("specs") or {}
    infra = s2.get("living_infra") or {}
    bus = s2.get("bus_stops") or {}
    pop = s2.get("population") or {}
    age_pop = s2.get("age_population") or {}
    rtms = s2.get("real_transactions") or {}
    region = s2.get("region") or {}
    sc = infra.get("schools") or {}
    land_pdf = parsed.get("land_use_plan")
    land_auto = s2.get("land_use_auto") or {}
    effective_land = land_pdf if land_pdf else (land_auto.get("land_use_plan") or {})

    # 상단 4 KPI
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("전용면적 / 층수", h.get("전용면적", "미기재"), delta=h.get("해당층_총층", "미기재"), border=True)
    with k2:
        pk_v = f"세대당 {specs['세대당_주차대수']}대" if specs.get("세대당_주차대수") else h.get("주차대수", "확인 필요")
        age_d = f"{specs['연식_년차']}년차 ({l.get('사용승인일', '')})" if specs.get("연식_년차") else l.get("사용승인일", "미기재")
        st.metric("주차 / 연식", pk_v, delta=age_d, border=True)
    with k3:
        if rtms.get("success") and rtms.get("count", 0) > 0:
            st.metric(
                f"최근 6개월 실거래 ({rtms['count']}건)",
                rtms.get("avg_price_text", "-"),
                delta=rtms.get("avg_per_sqm_text") if rtms.get("avg_per_sqm_text") not in ("", "-") else rtms.get("scope_label", ""),
                border=True,
            )
        else:
            st.metric(
                "학군 / 초품아",
                "초품아 도보권" if sc.get("chopuma") else (sc.get("nearest_elem") or "인근 학군"),
                delta=infra.get("nearest_subway") or f"버스 300m {bus.get('count_300m', '-')}개소",
                border=True,
            )
    with k4:
        if pop.get("success") and pop.get("stats"):
            ps = pop["stats"]
            d_txt = age_pop.get("summary", "").split("(")[0].strip()[:26] if age_pop.get("success") else f"세대당 {ps.get('세대당_인구', 0)}명"
            st.metric(f"{region.get('dong') or '행정동'} 인구", f"{int(ps.get('총_인구수', 0)):,}명", delta=d_txt, border=True)
        else:
            st.metric("용도지역", effective_land.get("용도지역", "확인 필요"), border=True)

    # 정밀 데이터 표 Expander (5개 탭)
    with st.expander("📊 주거 입지·학군·생활권·실거래가·서류 전체 정밀 데이터 표 보기", expanded=False):
        t1, t2, t3, t4, t5 = st.tabs(
            [
                "1. 매물·건축물대장·건물스펙",
                "2. 용도지역(토지이용)",
                "3. 학군·생활 인프라",
                "4. 국토부 최근 6개월 실거래가",
                "5. 버스·행정동·연령별 인구",
            ]
        )
        with t1:
            c1, c2 = st.columns(2)
            with c1:
                st.caption("매물 조건")
                st.dataframe(
                    _make_kv_df([
                        ("유형 / 거래", f"{prop_type} / {deal_type}"),
                        ("소재지", h.get("소재지", "미기재")),
                        ("전용 / 공급·계약면적", f"{h.get('전용면적', '미기재')} / {h.get('계약면적', '미기재')}"),
                        ("층수", h.get("해당층_총층", "미기재")),
                        ("가격(매매/보증금)", h.get("보증금", "미기재")),
                        ("월세 / 관리비", f"{h.get('월세', '미기재')} / {h.get('관리비', '미기재')}"),
                        ("주차대수", h.get("주차대수", "미기재")),
                    ]),
                    hide_index=True,
                    width="stretch",
                    alt="주거 매물 조건 표",
                )
            with c2:
                st.caption("건축물대장 & 건축HUB 스펙")
                st.dataframe(
                    _make_kv_df([
                        ("지번 주소", l.get("지번주소", "미기재")),
                        ("도로명 주소", l.get("도로명주소", "미기재")),
                        ("실제 건축물 용도", l.get("실제_건축물용도", "미기재")),
                        ("사용승인일 / 주구조", f"{l.get('사용승인일', '미기재')} / {l.get('주구조', '미기재')}"),
                        ("총 세대·호수", f"{specs.get('총_세대_호수', 0):,}세대·호" if specs.get("총_세대_호수") else "미확인"),
                        ("총 주차 / 세대당", f"{specs.get('총_주차대수', 0):,}대 (세대당 {specs.get('세대당_주차대수', 0)}대)" if specs.get("총_주차대수") else "미확인"),
                        ("승강기 / 대지·연면적", f"{specs.get('승강기_총수', 0)}대 / 대지 {specs.get('대지면적_㎡', 0)}㎡ · 연면적 {specs.get('연면적_㎡', 0)}㎡" if specs else "미확인"),
                    ]),
                    hide_index=True,
                    width="stretch",
                    alt="건축물대장 및 건축HUB 스펙 표",
                )
        with t2:
            if effective_land:
                st.dataframe(
                    _make_kv_df([
                        ("용도지역", effective_land.get("용도지역", "미기재")),
                        ("용도지구", effective_land.get("용도지구", "해당 없음")),
                        ("행위제한 핵심 사항", effective_land.get("행위제한_핵심사항", "특이사항 없음")),
                    ]),
                    hide_index=True,
                    width="stretch",
                    alt="용도지역 및 행위제한 표",
                )
            else:
                st.info("토지이용계획 조회 정보가 없습니다.")
        with t3:
            if infra.get("infra_rows"):
                if sc.get("chopuma"):
                    st.badge(f"초품아 도보 5분권 확인: {sc.get('nearest_elem')}", color="green")
                st.dataframe(
                    pd.DataFrame(infra["infra_rows"]),
                    hide_index=True,
                    width="stretch",
                    alt="주거 학군 및 생활 인프라 표",
                )
            else:
                st.info("생활 인프라 조회 데이터가 없습니다.")
        with t4:
            if rtms.get("success") and rtms.get("rows"):
                st.badge(rtms.get("summary", "국토부 실거래가"), color="green")
                st.dataframe(
                    pd.DataFrame(rtms["rows"]),
                    hide_index=True,
                    width="stretch",
                    alt="국토부 최근 6개월 실거래가 표",
                )
            else:
                st.info(rtms.get("notice") or rtms.get("summary") or "조회된 실거래가가 없습니다.")
        with t5:
            cb, cp = st.columns(2)
            with cb:
                st.caption("반경 300m·500m 버스정류장 (TAGO)")
                if bus.get("success") and bus.get("rows"):
                    st.badge(f"300m {bus.get('count_300m', 0)}개소 / 500m {bus.get('count_500m', 0)}개소", color="green")
                    st.dataframe(pd.DataFrame(bus["rows"]), hide_index=True, width="stretch", alt="인근 버스정류장 목록")
                else:
                    st.info(bus.get("notice") or "버스정류장 정보 없음")
            with cp:
                st.caption("행정동 인구 및 연령대 비중 (행정안전부)")
                if pop.get("success") and pop.get("stats"):
                    ps = pop["stats"]
                    st.badge(f"{ps.get('행정동명', '')} · 총 {int(ps.get('총_인구수', 0)):,}명 (세대당 {ps.get('세대당_인구', 0)}명)", color="green")
                if age_pop.get("success") and age_pop.get("rows"):
                    st.badge(age_pop.get("summary", ""), color="blue")
                    st.dataframe(pd.DataFrame(age_pop["rows"]), hide_index=True, width="stretch", alt="행정동 연령대별 인구 비중 표")
                else:
                    st.info(age_pop.get("notice") or "연령별 인구 정보 없음")

    # 4. 출력물 (ASDIE 3종 + 고객제안서 + 일괄 ZIP + 저장)
    st.divider()
    blog_text = st.session_state["res_blog_text"]
    naver_ad_text = st.session_state["res_naver_ad_text"]
    daangn_text = st.session_state["res_daangn_text"]
    daangn_len = st.session_state["res_daangn_body_len"]
    s3_err = st.session_state["res_stage3_error"]
    memo_saved = (st.session_state.get("res_extracted_raw") or {}).get("field_memo", "")

    jpg_bytes, pdf_bytes = b"", b""
    if report:
        if not blog_text:
            blog_text = build_residential_blog_text(prop_type, deal_type, parsed, s2, report, memo_saved)
        if not naver_ad_text:
            naver_ad_text = build_residential_naver_ad_text(prop_type, deal_type, parsed, s2, report, memo_saved)
        if not daangn_text:
            daangn_text, daangn_len = build_residential_daangn_ad_text(prop_type, deal_type, parsed, s2, report, memo_saved)
        jpg_bytes, pdf_bytes = generate_residential_proposal_files(
            property_type=prop_type,
            deal_type=deal_type,
            parsed_result=parsed,
            stage2_result=s2,
            report=report,
            field_memo=memo_saved,
            photo_bytes=st.session_state.get("res_photo_bytes"),
        )

    ac1, ac2, ac3, ac4 = st.columns([2.1, 1.0, 1.5, 1.0])
    with ac1:
        st.subheader("📦 최종 출력물 (주거 ASDIE 3종 · 고객제안서)")
    with ac2:
        if st.button("💾 분석 결과 저장", type="primary", width="stretch", key="res_save_btn"):
            if not report:
                st.warning("저장할 AI 리포트가 없습니다.")
            else:
                addr = l.get("지번주소") if l.get("지번주소") not in ("", "미기재", None) else (l.get("도로명주소") or h.get("소재지") or "주거 매물")
                title = f"[주거·{prop_type}] {addr} ({h.get('전용면적', '')} · {h.get('보증금', '')})".replace(" · )", ")")
                payload = {
                    "record_type": "residential",
                    "property_type": prop_type,
                    "deal_type": deal_type,
                    "complex_name": st.session_state["res_complex_name"],
                    "features": st.session_state["res_features"],
                    "parsed_result": parsed,
                    "stage2_result": s2,
                    "stage3_report": report,
                    "blog_text": blog_text,
                    "naver_ad_text": naver_ad_text,
                    "daangn_text": daangn_text,
                    "daangn_body_len": daangn_len,
                    "field_memo": memo_saved,
                }
                ok, rec_id, backend = save_analysis_record(
                    title=title,
                    address=addr,
                    payload=payload,
                    supabase_url=supabase_url,
                    supabase_key=supabase_key,
                    record_id=st.session_state.get("res_record_id"),
                )
                if ok:
                    st.session_state["res_record_id"] = rec_id
                    where = "Supabase 클라우드" if backend == "supabase" else "로컬 보관함"
                    st.session_state["res_storage_notice"] = f"✅ `{title}` 저장 완료 ({where})"
                    st.rerun()
    with ac3:
        if report and trigger_multi_file_download is not None:
            if st.button(
                "📥 전체 파일 일괄 다운로드 (5종)",
                type="primary",
                width="stretch",
                key="res_all_individual_dl_btn",
                help="압축(ZIP) 없이 네이버블로그.txt · 네이버광고.txt · 당근광고.txt · 고객제안서.jpg · 고객제안서.pdf 5개 개별 파일을 한 번에 내려받습니다.",
            ):
                trigger_multi_file_download(
                    [
                        ("네이버블로그.txt", blog_text.encode("utf-8"), "text/plain;charset=utf-8"),
                        ("네이버광고.txt", naver_ad_text.encode("utf-8"), "text/plain;charset=utf-8"),
                        ("당근광고.txt", daangn_text.encode("utf-8"), "text/plain;charset=utf-8"),
                        ("고객제안서.jpg", jpg_bytes, "image/jpeg"),
                        ("고객제안서.pdf", pdf_bytes, "application/pdf"),
                    ]
                )
                st.toast("📥 개별 파일 5종 다운로드를 시작합니다! (브라우저 상단에 '여러 파일 다운로드 허용'이 뜨면 [허용]을 눌러주세요)")

    if report and render_direct_folder_save_widget is not None:
        render_direct_folder_save_widget(
            [
                ("네이버블로그.txt", blog_text.encode("utf-8"), "text/plain;charset=utf-8"),
                ("네이버광고.txt", naver_ad_text.encode("utf-8"), "text/plain;charset=utf-8"),
                ("당근광고.txt", daangn_text.encode("utf-8"), "text/plain;charset=utf-8"),
                ("고객제안서.jpg", jpg_bytes, "image/jpeg"),
                ("고객제안서.pdf", pdf_bytes, "application/pdf"),
            ],
            widget_key="res_dir_save",
        )
    with ac4:
        if st.button("🔄 AI 원고 재생성", width="stretch", key="res_regen_btn"):
            if not gemini_key:
                st.warning("GEMINI_API_KEY가 설정되어 있지 않습니다.")
            else:
                with st.spinner(f"Gemini ({gemini_model_name})로 주거 원고를 재생성 중입니다..."):
                    try:
                        nr = generate_residential_ai_report(
                            api_key=gemini_key,
                            property_type=prop_type,
                            deal_type=deal_type,
                            parsed_result=parsed,
                            stage2_result=s2,
                            field_memo=memo_saved,
                            res_checklist={
                                "property_type": prop_type,
                                "deal_type": deal_type,
                                "complex_name": st.session_state["res_complex_name"],
                                "features": st.session_state["res_features"],
                            },
                        )
                        st.session_state["res_stage3_report"] = nr
                        st.session_state["res_blog_text"] = build_residential_blog_text(prop_type, deal_type, parsed, s2, nr, memo_saved)
                        st.session_state["res_naver_ad_text"] = build_residential_naver_ad_text(prop_type, deal_type, parsed, s2, nr, memo_saved)
                        nd, ndl = build_residential_daangn_ad_text(prop_type, deal_type, parsed, s2, nr, memo_saved)
                        st.session_state["res_daangn_text"] = nd
                        st.session_state["res_daangn_body_len"] = ndl
                        st.session_state["res_stage3_error"] = ""
                        st.rerun()
                    except Exception as exc:
                        st.session_state["res_stage3_error"] = str(exc)
                        st.rerun()

    if st.session_state.get("res_storage_notice"):
        st.success(st.session_state["res_storage_notice"])

    if s3_err:
        if "429" in s3_err or "RESOURCE_EXHAUSTED" in s3_err:
            err_msg = "⚠️ 현재 Gemini 무료 API 일일 한도(429)가 소진되었습니다. 잠시 후 다시 시도해 주세요."
        else:
            err_msg = f"주거 AI 원고 생성 오류: {s3_err}"
        if report:
            st.warning(f"{err_msg} (기존 저장된 원고와 고객제안서는 아래에서 그대로 이용 가능합니다.)")
        else:
            st.error(err_msg)
            return

    if not report:
        st.info("AI 리포트가 아직 생성되지 않았습니다.")
        return

    tb, tn, td, tp = st.tabs(
        [
            "1. 📝 네이버블로그 (.txt)",
            "2. 🏢 네이버광고 (.txt)",
            "3. 🥕 당근광고 (.txt · 900자)",
            "4. 🖼️ 고객제안서 (JPG / PDF)",
        ]
    )
    with tb:
        st.download_button(
            label="💾 네이버블로그.txt 다운로드",
            data=blog_text.encode("utf-8"),
            file_name="네이버블로그.txt",
            mime="text/plain",
            type="primary",
            width="stretch",
            key="res_dl_blog",
        )
        st.code(blog_text, language="markdown")
    with tn:
        st.download_button(
            label="💾 네이버광고.txt 다운로드",
            data=naver_ad_text.encode("utf-8"),
            file_name="네이버광고.txt",
            mime="text/plain",
            type="primary",
            width="stretch",
            key="res_dl_naver",
        )
        st.code(naver_ad_text, language="text")
    with td:
        st.badge(f"본문 공백 포함 {daangn_len:,}자 (950자 이내 준수 · 사무소 정보 블록 제외)", color="orange")
        st.download_button(
            label="💾 당근광고.txt 다운로드",
            data=daangn_text.encode("utf-8"),
            file_name="당근광고.txt",
            mime="text/plain",
            type="primary",
            width="stretch",
            key="res_dl_daangn",
        )
        st.code(daangn_text, language="text")
    with tp:
        extra_p = st.file_uploader(
            "대표 외관/내부 사진 변경 또는 추가 (선택 · .jpg / .png)",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"res_photo_override_{nonce}",
        )
        if extra_p is not None:
            nb = extra_p.getvalue()
            if st.session_state.get("res_photo_bytes") != nb:
                st.session_state["res_photo_bytes"] = nb
                st.rerun()

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                label="🖼️ 고객제안서.jpg 다운로드 (카톡 전송용)",
                data=jpg_bytes,
                file_name="고객제안서.jpg",
                mime="image/jpeg",
                type="primary",
                width="stretch",
                key="res_dl_jpg",
            )
        with d2:
            st.download_button(
                label="📄 고객제안서.pdf 다운로드 (A4 1장)",
                data=pdf_bytes,
                file_name="고객제안서.pdf",
                mime="application/pdf",
                width="stretch",
                key="res_dl_pdf",
            )
        st.image(jpg_bytes, caption="카톡 전송용 1장 주거 고객제안서 (A4 미리보기)", width="stretch")

    if render_internal_brokerage_card is not None:
        render_internal_brokerage_card(parsed, memo_saved)
