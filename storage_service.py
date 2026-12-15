from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import requests

BASE_DIR = Path(__file__).resolve().parent
LOCAL_STORE_PATH = BASE_DIR / "saved_analyses.json"
SUPABASE_TABLE = "sangga_analysis_history"
DEFAULT_TIMEOUT = 10

SUPABASE_CREATE_TABLE_SQL = """CREATE TABLE IF NOT EXISTS public.sangga_analysis_history (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  address TEXT DEFAULT '',
  created_at TIMESTAMPTZ DEFAULT NOW(),
  payload JSONB NOT NULL
);

ALTER TABLE public.sangga_analysis_history ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE tablename = 'sangga_analysis_history' AND policyname = 'allow_all_sangga_history'
  ) THEN
    CREATE POLICY allow_all_sangga_history
      ON public.sangga_analysis_history
      FOR ALL
      USING (true)
      WITH CHECK (true);
  END IF;
END $$;"""


def _supabase_headers(supabase_key: str) -> dict[str, str]:
    key = (supabase_key or "").strip()
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }


def _supabase_endpoint(supabase_url: str) -> str:
    return f"{supabase_url.strip().rstrip('/')}/rest/v1/{SUPABASE_TABLE}"


def check_supabase_table_ready(supabase_url: str, supabase_key: str) -> tuple[bool, str]:
    """Supabase 저장 테이블(sangga_analysis_history) 접근 가능 여부를 확인합니다."""
    if not (supabase_url or "").strip() or not (supabase_key or "").strip():
        return False, "SUPABASE_URL / SUPABASE_KEY 미설정"

    try:
        resp = requests.get(
            _supabase_endpoint(supabase_url),
            headers=_supabase_headers(supabase_key),
            params={"select": "id", "limit": "1"},
            timeout=6,
        )
        if resp.ok:
            return True, "Supabase 클라우드 영구 저장 연결됨"
        if resp.status_code in (404, 400) and (
            "Could not find the table" in resp.text or "does not exist" in resp.text or "PGRST205" in resp.text
        ):
            return False, "Supabase 테이블 미생성 (SQL 1회 실행 필요)"
        return False, f"Supabase 응답 오류 ({resp.status_code})"
    except Exception as exc:
        return False, f"Supabase 연결 실패: {exc}"


# -----------------------------------------------------------------------------
# 로컬 JSON 폴백 저장소 (Supabase 미생성 시에도 즉시 저장/불러오기/삭제 지원)
# -----------------------------------------------------------------------------
def _load_local_items() -> list[dict[str, Any]]:
    if not LOCAL_STORE_PATH.exists():
        return []
    try:
        data = json.loads(LOCAL_STORE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_local_items(items: list[dict[str, Any]]) -> None:
    LOCAL_STORE_PATH.write_text(
        json.dumps(items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# -----------------------------------------------------------------------------
# 공개 CRUD API: 목록 조회 / 저장 / 단건 불러오기 / 삭제
# -----------------------------------------------------------------------------
def list_saved_analyses(
    supabase_url: str = "",
    supabase_key: str = "",
    limit: int = 50,
) -> tuple[list[dict[str, Any]], str]:
    """저장된 분석 목록(가벼운 메타데이터만)을 최신순으로 조회합니다."""
    if (supabase_url or "").strip() and (supabase_key or "").strip():
        try:
            resp = requests.get(
                _supabase_endpoint(supabase_url),
                headers=_supabase_headers(supabase_key),
                params={
                    "select": "id,title,address,created_at",
                    "order": "created_at.desc",
                    "limit": str(limit),
                },
                timeout=DEFAULT_TIMEOUT,
            )
            if resp.ok:
                rows = resp.json()
                if isinstance(rows, list):
                    return rows, "supabase"
        except Exception:
            pass

    local_items = _load_local_items()
    metas = [
        {
            "id": it.get("id", ""),
            "title": it.get("title", ""),
            "address": it.get("address", ""),
            "created_at": it.get("created_at", ""),
        }
        for it in local_items[:limit]
    ]
    return metas, "local"


def save_analysis_record(
    title: str,
    address: str,
    payload: dict[str, Any],
    supabase_url: str = "",
    supabase_key: str = "",
    record_id: Optional[str] = None,
) -> tuple[bool, str, str]:
    """분석 결과 1건을 저장(또는 갱신)합니다. 반환: (성공여부, 저장ID, 저장소구분/메시지)."""
    rec_id = record_id or uuid.uuid4().hex[:12]
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    clean_title = (title or address or "상가 상권분석").strip()[:120]

    if (supabase_url or "").strip() and (supabase_key or "").strip():
        try:
            headers = {
                **_supabase_headers(supabase_key),
                "Prefer": "resolution=merge-duplicates,return=minimal",
            }
            resp = requests.post(
                _supabase_endpoint(supabase_url),
                headers=headers,
                json={
                    "id": rec_id,
                    "title": clean_title,
                    "address": (address or "").strip(),
                    "created_at": datetime.now().astimezone().isoformat(),
                    "payload": payload,
                },
                timeout=DEFAULT_TIMEOUT,
            )
            if resp.ok:
                return True, rec_id, "supabase"
        except Exception:
            pass

    # 로컬 폴백 저장 (최대 100건 유지해 경량 유지)
    items = [it for it in _load_local_items() if it.get("id") != rec_id]
    items.insert(
        0,
        {
            "id": rec_id,
            "title": clean_title,
            "address": (address or "").strip(),
            "created_at": now_iso,
            "payload": payload,
        },
    )
    _save_local_items(items[:100])
    return True, rec_id, "local"


def load_analysis_record(
    record_id: str,
    supabase_url: str = "",
    supabase_key: str = "",
) -> tuple[Optional[dict[str, Any]], str]:
    """저장된 특정 분석 ID의 전체 payload를 불러옵니다."""
    if not record_id:
        return None, "invalid"

    if (supabase_url or "").strip() and (supabase_key or "").strip():
        try:
            resp = requests.get(
                _supabase_endpoint(supabase_url),
                headers=_supabase_headers(supabase_key),
                params={
                    "select": "id,title,address,created_at,payload",
                    "id": f"eq.{record_id}",
                    "limit": "1",
                },
                timeout=DEFAULT_TIMEOUT,
            )
            if resp.ok:
                rows = resp.json()
                if isinstance(rows, list) and rows:
                    return rows[0], "supabase"
        except Exception:
            pass

    for item in _load_local_items():
        if item.get("id") == record_id:
            return item, "local"

    return None, "not_found"


def delete_analysis_record(
    record_id: str,
    supabase_url: str = "",
    supabase_key: str = "",
) -> tuple[bool, str]:
    """저장된 분석 기록 1건을 삭제합니다."""
    if not record_id:
        return False, "invalid"

    deleted_sb = False
    if (supabase_url or "").strip() and (supabase_key or "").strip():
        try:
            resp = requests.delete(
                _supabase_endpoint(supabase_url),
                headers=_supabase_headers(supabase_key),
                params={"id": f"eq.{record_id}"},
                timeout=DEFAULT_TIMEOUT,
            )
            if resp.ok:
                deleted_sb = True
        except Exception:
            pass

    local_items = _load_local_items()
    filtered = [it for it in local_items if it.get("id") != record_id]
    deleted_local = len(filtered) < len(local_items)
    if deleted_local:
        _save_local_items(filtered)

    if deleted_sb:
        return True, "supabase"
    if deleted_local:
        return True, "local"
    return False, "not_found"
