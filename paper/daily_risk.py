"""Persistent daily loss guard keyed to the broker's own trading-day date."""
import sqlite3
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path


class DailyRiskLedger:
    def __init__(self, database_path: str):
        self.database_path = database_path
        if database_path != ":memory:":
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(database_path, timeout=10)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS daily_risk (
                broker_day TEXT PRIMARY KEY,
                starting_equity REAL NOT NULL,
                latest_equity REAL NOT NULL,
                loss_limit_fraction REAL NOT NULL,
                loss_fraction REAL NOT NULL,
                halted INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            )""")
            db.commit()
        finally:
            db.close()

    @staticmethod
    def _validate(server_time: datetime, equity: float, limit: float) -> str:
        if not isinstance(server_time, datetime) or server_time.tzinfo is None or server_time.utcoffset() is None:
            raise ValueError("broker_server_time must be timezone-aware")
        if not isfinite(float(equity)) or equity <= 0:
            raise ValueError("equity must be finite and positive")
        if not isfinite(float(limit)) or not 0 < limit <= 0.02:
            raise ValueError("daily loss limit must be greater than 0 and no more than the proposed 2% safety ceiling")
        return server_time.date().isoformat()

    def mark_equity(self, server_time: datetime, equity: float, limit: float) -> dict:
        day = self._validate(server_time, equity, limit)
        db = sqlite3.connect(self.database_path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            latest = db.execute("SELECT MAX(broker_day) AS day FROM daily_risk").fetchone()["day"]
            if latest is not None and day < latest:
                raise ValueError("stale broker trading-day timestamp; daily risk reset rejected")
            row = db.execute("SELECT * FROM daily_risk WHERE broker_day=?", (day,)).fetchone()
            if row is None:
                start = float(equity)
                loss = 0.0
                halted = 0
                db.execute("""INSERT INTO daily_risk
                    (broker_day,starting_equity,latest_equity,loss_limit_fraction,loss_fraction,halted,updated_at)
                    VALUES (?,?,?,?,?,?,?)""",
                    (day, start, equity, limit, loss, halted, server_time.isoformat()))
            else:
                if abs(row["loss_limit_fraction"] - limit) > 1e-12:
                    raise ValueError("daily loss limit cannot change during a broker trading day")
                # Reject out-of-order marks even when they share the same broker day.
                # Compare instants in UTC so different explicit offsets cannot bypass ordering.
                previous_time = datetime.fromisoformat(row["updated_at"])
                if previous_time.tzinfo is None or previous_time.utcoffset() is None:
                    raise ValueError("stored daily risk timestamp is invalid; refusing unsafe update")
                if server_time.astimezone(timezone.utc) <= previous_time.astimezone(timezone.utc):
                    raise ValueError("stale or duplicate broker timestamp; daily risk mark rejected")
                start = row["starting_equity"]
                loss = max(0.0, (start - float(equity)) / start)
                halted = int(bool(row["halted"]) or loss >= limit)
                db.execute("""UPDATE daily_risk SET latest_equity=?,loss_fraction=?,halted=?,updated_at=?
                    WHERE broker_day=?""", (equity, loss, halted, server_time.isoformat(), day))
            db.commit()
            return {"broker_day": day, "starting_equity": start, "latest_equity": equity,
                    "daily_loss_fraction": loss, "daily_loss_limit_fraction": limit,
                    "entries_halted": bool(halted), "risk_reducing_closes_allowed": True}
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def status(self, server_time: datetime, limit: float) -> dict:
        day = self._validate(server_time, 1.0, limit)
        db = sqlite3.connect(self.database_path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            row = db.execute("SELECT * FROM daily_risk WHERE broker_day=?", (day,)).fetchone()
            if row is None:
                return {"broker_day": day, "initialized": False, "entries_allowed": False,
                        "reason": "daily risk has not been initialized"}
            return {"broker_day": day, "initialized": True, "starting_equity": row["starting_equity"],
                    "latest_equity": row["latest_equity"], "daily_loss_fraction": row["loss_fraction"],
                    "daily_loss_limit_fraction": row["loss_limit_fraction"],
                    "entries_halted": bool(row["halted"]), "entries_allowed": not bool(row["halted"]),
                    "risk_reducing_closes_allowed": True}
        finally:
            db.close()

    def assert_entry_allowed(self, server_time: datetime, limit: float) -> dict:
        day = self._validate(server_time, 1.0, limit)
        db = sqlite3.connect(self.database_path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            row = db.execute("SELECT * FROM daily_risk WHERE broker_day=?", (day,)).fetchone()
            if row is None:
                raise ValueError("daily risk not initialized for this broker trading day; mark equity before entries")
            if abs(row["loss_limit_fraction"] - limit) > 1e-12:
                raise ValueError("daily loss limit does not match the active broker trading-day policy")
            if row["halted"]:
                raise ValueError("daily loss limit reached; new paper entries are halted")
            return {"broker_day": day, "entries_allowed": True,
                    "daily_loss_fraction": row["loss_fraction"],
                    "daily_loss_limit_fraction": row["loss_limit_fraction"]}
        finally:
            db.close()
