"""Durable SQLite audit log for orchestration decisions.

Only a hash of the input prices is persisted; raw market data and credentials are not.
"""
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class AuditStore:
    def __init__(self, database_path: str | None = None):
        self.database_path = database_path or os.getenv(
            "OLYMPUS_AUDIT_DB", "data/olympus_audit.sqlite3"
        )
        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS decision_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    data_as_of TEXT NOT NULL,
                    input_sha256 TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    risk_veto INTEGER NOT NULL,
                    volatility_veto INTEGER NOT NULL,
                    audit_version INTEGER NOT NULL DEFAULT 1
                )
            """)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_decision_events_created_at "
                "ON decision_events(created_at)"
            )

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.database_path, timeout=5)
        connection.execute("PRAGMA synchronous=FULL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def record(self, event: dict[str, Any]) -> None:
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO decision_events
                (trace_id, created_at, data_as_of, input_sha256, decision,
                 reason, risk_veto, volatility_veto)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                event["trace_id"], event["created_at"], event["data_as_of"],
                event["input_sha256"], event["decision"], event["reason"],
                int(event["risk_veto"]), int(event["volatility_veto"]),
            ))

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute("""
                SELECT trace_id, created_at, data_as_of, input_sha256, decision,
                       reason, risk_veto, volatility_veto, audit_version
                FROM decision_events ORDER BY id DESC LIMIT ?
            """, (limit,)).fetchall()
            return [dict(row) for row in rows]
