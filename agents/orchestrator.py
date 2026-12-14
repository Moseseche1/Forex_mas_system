"""Supervised research-cycle coordinator. This module cannot execute broker orders."""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from agents.engine import analyze_market


class ResearchOrchestrator:
    """Coordinate the existing specialist ensemble and persist auditable research cycles.

    Deliberately excluded: broker clients, order submission, credentials, background
    scheduling, and any path that can authorize live or demo execution.
    """

    def __init__(self, database_path: str):
        self.database_path = database_path
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS research_cycles (
                    cycle_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    decision TEXT NOT NULL CHECK(decision IN ('long','short','no_trade')),
                    confidence REAL NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_research_cycles_created "
                "ON research_cycles(created_at)"
            )

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.database_path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=10000")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def evaluate_cycle(
        self,
        *,
        symbol: str,
        timeframe: str,
        closes: Sequence[float],
        risk_fraction: float = 0.01,
        current_drawdown: float = 0.0,
        max_bar_volatility: float = 0.01,
    ) -> dict:
        normalized_symbol = symbol.strip().upper()
        if not re.fullmatch(r"[A-Z]{6}", normalized_symbol):
            raise ValueError("symbol must be a six-letter FX pair")
        if not timeframe or len(timeframe) > 8:
            raise ValueError("timeframe must be a non-empty label of at most 8 characters")

        analysis = analyze_market(
            list(closes),
            risk_fraction=risk_fraction,
            current_drawdown=current_drawdown,
            max_bar_volatility=max_bar_volatility,
        )
        cycle_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        # A research recommendation is never an execution instruction.
        record = {
            "cycle_id": cycle_id,
            "symbol": normalized_symbol,
            "timeframe": timeframe.upper(),
            "created_at": created_at,
            "decision": analysis["decision"],
            "confidence": analysis["confidence"],
            "agents": analysis["agents"],
            "execution": {
                "mode": "research_only",
                "execution_authorized": False,
                "broker_order_sent": False,
                "reason": "Broker execution is disabled by design.",
            },
        }
        payload = json.dumps(record, sort_keys=True, separators=(",", ":"))
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO research_cycles
                (cycle_id,symbol,timeframe,created_at,decision,confidence,payload_json)
                VALUES (?,?,?,?,?,?,?)
                """,
                (
                    cycle_id,
                    normalized_symbol,
                    timeframe.upper(),
                    created_at,
                    analysis["decision"],
                    float(analysis["confidence"]),
                    payload,
                ),
            )
        return record

    def list_cycles(self, *, limit: int = 50) -> list[dict]:
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        with self._connect() as db:
            rows = db.execute(
                "SELECT payload_json FROM research_cycles "
                "ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]
