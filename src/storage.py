"""Durable SQLite persistence for sessions, verified turns, and audit logs (stdlib only).

Stores session ownership `(session_id, owner_user_id)` so cross-user session
hijacking is blocked deterministically, persists structured verified turn outputs
for tamper-proof server-side PDF export, and records an immutable audit trail.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.data_vault import DataVaultRepository

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT / "data" / "workbench.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class WorkbenchStore:
    def __init__(self, db_path: Optional[Path] = None, seed_vault: bool = True) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self.vault = DataVaultRepository(self._conn, self._lock)
        if seed_vault:
            self.vault.seed_reference_and_sample_vault()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    state_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turns (
                    turn_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    owner_user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    status TEXT NOT NULL,
                    status_label TEXT NOT NULL,
                    visual_json TEXT,
                    sources_json TEXT,
                    latency_ms REAL,
                    trace_id TEXT
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    resource TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail TEXT
                );
                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    suite_version TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    pillar_scores_json TEXT NOT NULL,
                    overall_pass_rate REAL NOT NULL,
                    created_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS eval_case_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    pillar TEXT NOT NULL,
                    persona TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES eval_runs(run_id)
                );
                CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, created_utc);
                CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_events(timestamp_utc DESC);
                """
            )
            self._conn.commit()

    def create_session(self, owner_user_id: str, role: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        sid = session_id or f"sess-{uuid.uuid4().hex[:12]}"
        created = _utc_now()
        state: Dict[str, Any] = {"verified_runs": [], "active_costing_args": {}, "last_summary": ""}
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions(session_id, owner_user_id, role, created_utc, state_json) VALUES (?, ?, ?, ?, ?)",
                (sid, owner_user_id, role, created, json.dumps(state)),
            )
            self._conn.commit()
        return {"session_id": sid, "owner_user_id": owner_user_id, "role": role, "created_utc": created, "state": state}

    def get_session_owned(self, session_id: str, owner_user_id: str) -> Optional[Dict[str, Any]]:
        """Return session dict if owned by `owner_user_id`, None if missing, raise PermissionError on mismatch."""
        with self._lock:
            row = self._conn.execute(
                "SELECT session_id, owner_user_id, role, created_utc, state_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        if row["owner_user_id"] != owner_user_id:
            raise PermissionError("Session does not belong to the authenticated user.")
        try:
            state = json.loads(row["state_json"] or "{}")
        except Exception:
            state = {}
        return {
            "session_id": row["session_id"],
            "owner_user_id": row["owner_user_id"],
            "role": row["role"],
            "created_utc": row["created_utc"],
            "state": state,
        }

    def update_session_state(self, session_id: str, state: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET state_json = ? WHERE session_id = ?",
                (json.dumps(state), session_id),
            )
            self._conn.commit()

    def record_turn(
        self,
        session_id: str,
        owner_user_id: str,
        role: str,
        prompt: str,
        answer: str,
        status: str,
        status_label: str,
        visual_data: Optional[Dict[str, Any]] = None,
        sources: Optional[List[Dict[str, str]]] = None,
        latency_ms: float = 0.0,
        trace_id: str = "",
        turn_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        tid = turn_id or f"turn-{uuid.uuid4().hex[:12]}"
        created = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO turns(
                    turn_id, session_id, owner_user_id, role, created_utc,
                    prompt, answer, status, status_label, visual_json, sources_json, latency_ms, trace_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    session_id,
                    owner_user_id,
                    role,
                    created,
                    prompt,
                    answer,
                    status,
                    status_label,
                    json.dumps(visual_data) if visual_data is not None else None,
                    json.dumps(sources or []),
                    float(latency_ms or 0.0),
                    trace_id,
                ),
            )
            self._conn.commit()
        return {
            "turn_id": tid,
            "session_id": session_id,
            "created_utc": created,
            "status": status,
            "status_label": status_label,
        }

    def list_session_turns(self, session_id: str, owner_user_id: str) -> List[Dict[str, Any]]:
        sess = self.get_session_owned(session_id, owner_user_id)
        if sess is None:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT turn_id, session_id, role, created_utc, prompt, answer, status,
                       status_label, visual_json, sources_json, latency_ms
                FROM turns
                WHERE session_id = ? AND owner_user_id = ?
                ORDER BY created_utc ASC, rowid ASC
                """,
                (session_id, owner_user_id),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "turn_id": r["turn_id"],
                    "session_id": r["session_id"],
                    "role": r["role"],
                    "timestamp": r["created_utc"],
                    "prompt": r["prompt"],
                    "answer": r["answer"],
                    "status": r["status"],
                    "status_label": r["status_label"],
                    "visual_data": json.loads(r["visual_json"]) if r["visual_json"] else None,
                    "sources": json.loads(r["sources_json"] or "[]"),
                    "latency_ms": r["latency_ms"],
                }
            )
        return out

    def record_audit(
        self,
        request_id: str,
        user_id: str,
        role: str,
        action: str,
        resource: str,
        status: str,
        detail: str = "",
    ) -> None:
        eid = f"aud-{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_events(event_id, timestamp_utc, request_id, user_id, role, action, resource, status, detail)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, _utc_now(), request_id, user_id, role, action, resource, status, detail[:500]),
            )
            self._conn.commit()

    def list_audit_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(int(limit or 100), 500))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT event_id, timestamp_utc, request_id, user_id, role, action, resource, status, detail
                FROM audit_events
                ORDER BY timestamp_utc DESC, rowid DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_eval_run(
        self,
        suite_version: str,
        model_id: str,
        provider: str,
        pillar_scores: Dict[str, Any],
        overall_pass_rate: float,
        cases: List[Dict[str, Any]],
        run_id: Optional[str] = None,
    ) -> str:
        rid = run_id or f"eval-{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO eval_runs(run_id, suite_version, model_id, provider, pillar_scores_json, overall_pass_rate, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (rid, suite_version, model_id, provider, json.dumps(pillar_scores), float(overall_pass_rate), _utc_now()),
            )
            for c in cases:
                self._conn.execute(
                    """
                    INSERT INTO eval_case_results(run_id, case_id, pillar, persona, passed, metrics_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rid,
                        str(c.get("case_id") or ""),
                        str(c.get("pillar") or ""),
                        str(c.get("persona") or ""),
                        int(bool(c.get("passed", False))),
                        json.dumps(c.get("metrics") or {}),
                    ),
                )
            self._conn.commit()
        return rid

    def list_eval_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(int(limit or 20), 100))
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id, suite_version, model_id, provider, pillar_scores_json, overall_pass_rate, created_utc FROM eval_runs ORDER BY created_utc DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [
            {
                "run_id": r["run_id"],
                "suite_version": r["suite_version"],
                "model_id": r["model_id"],
                "provider": r["provider"],
                "pillar_scores": json.loads(r["pillar_scores_json"] or "{}"),
                "overall_pass_rate": r["overall_pass_rate"],
                "created_utc": r["created_utc"],
            }
            for r in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
