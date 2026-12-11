"""Durable SQLite ledger for simulated positions only; never connects to a broker."""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class PaperLedger:
    def __init__(self, database_path: str):
        self.database_path = database_path
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS paper_positions (
                    id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL CHECK(side IN ('long','short')),
                    volume_lots REAL NOT NULL CHECK(volume_lots > 0),
                    entry_price REAL NOT NULL CHECK(entry_price > 0),
                    stop_price REAL NOT NULL CHECK(stop_price > 0),
                    target_price REAL,
                    tick_size REAL NOT NULL CHECK(tick_size > 0),
                    tick_value_per_lot REAL NOT NULL CHECK(tick_value_per_lot > 0),
                    commission_per_lot REAL NOT NULL DEFAULT 0,
                    risk_budget REAL NOT NULL,
                    estimated_loss REAL NOT NULL,
                    cycle_key TEXT UNIQUE,
                    status TEXT NOT NULL CHECK(status IN ('open','closed')),
                    opened_at TEXT NOT NULL,
                    closed_at TEXT,
                    exit_price REAL,
                    realized_pnl REAL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_paper_status ON paper_positions(status)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_paper_opened ON paper_positions(opened_at)")
            columns = {row[1] for row in db.execute("PRAGMA table_info(paper_positions)")}
            if "cycle_key" not in columns:
                db.execute("ALTER TABLE paper_positions ADD COLUMN cycle_key TEXT")
                db.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_paper_cycle_key ON paper_positions(cycle_key)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS paper_daily_state (
                    utc_day TEXT PRIMARY KEY,
                    day_start_equity REAL NOT NULL CHECK(day_start_equity > 0)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS paper_marks (
                    symbol TEXT PRIMARY KEY,
                    mark_price REAL NOT NULL CHECK(mark_price > 0),
                    observed_at TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS paper_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    entity_id TEXT,
                    occurred_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
            """)

    @contextmanager
    def _db(self):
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

    @staticmethod
    def _serialize(row):
        return dict(row) if row else None

    @staticmethod
    def _event(db, event_type, entity_id, payload, now):
        import json
        db.execute(
            "INSERT INTO paper_events(event_id,event_type,entity_id,occurred_at,payload_json) VALUES(?,?,?,?,?)",
            (str(uuid.uuid4()), event_type, entity_id, now,
             json.dumps(payload, sort_keys=True, separators=(",", ":"))),
        )

    def create_position(self, *, symbol, side, volume_lots, entry_price, stop_price,
                        target_price, tick_size, tick_value_per_lot, commission_per_lot,
                        risk_budget, estimated_loss):
        position_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        values = {
            "symbol": symbol, "side": side, "volume_lots": volume_lots,
            "entry_price": entry_price, "stop_price": stop_price,
            "risk_budget": risk_budget, "estimated_loss": estimated_loss,
        }
        with self._db() as db:
            db.execute("""
                INSERT INTO paper_positions
                (id,symbol,side,volume_lots,entry_price,stop_price,target_price,
                 tick_size,tick_value_per_lot,commission_per_lot,risk_budget,
                 estimated_loss,status,opened_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (position_id,symbol,side,volume_lots,entry_price,stop_price,target_price,
                  tick_size,tick_value_per_lot,commission_per_lot,risk_budget,
                  estimated_loss,"open",now))
            self._event(db, "position_opened", position_id, values, now)
            row = db.execute("SELECT * FROM paper_positions WHERE id=?", (position_id,)).fetchone()
        return self._serialize(row)

    def create_position_guarded(self, *, day_start_iso, daily_loss_limit, portfolio_risk_limit,
                                max_mark_age_seconds=60, cycle_key=None, **position):
        """Atomically enforce daily and aggregate risk gates before recording a paper position."""
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        position_id = str(uuid.uuid4())
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if cycle_key is not None:
                existing = db.execute(
                    "SELECT * FROM paper_positions WHERE cycle_key=?", (cycle_key,)
                ).fetchone()
                if existing:
                    return self._serialize(existing)
            realized_row = db.execute(
                "SELECT COALESCE(SUM(realized_pnl),0) AS pnl FROM paper_positions "
                "WHERE status='closed' AND closed_at>=?", (day_start_iso,)
            ).fetchone()
            realized = float(realized_row["pnl"])
            open_rows = db.execute(
                "SELECT * FROM paper_positions WHERE status='open'"
            ).fetchall()
            open_risk = sum(float(row["estimated_loss"]) for row in open_rows)
            unrealized = 0.0
            missing = []
            for row in open_rows:
                mark = db.execute(
                    "SELECT mark_price, observed_at FROM paper_marks WHERE symbol=?",
                    (row["symbol"],)
                ).fetchone()
                if not mark:
                    missing.append(row["symbol"])
                    continue
                try:
                    age = (now_dt - datetime.fromisoformat(mark["observed_at"])).total_seconds()
                except (ValueError, TypeError):
                    age = max_mark_age_seconds + 1
                if age < -5 or age > max_mark_age_seconds:
                    missing.append(row["symbol"])
                    continue
                direction = 1 if row["side"] == "long" else -1
                gross = ((float(mark["mark_price"]) - float(row["entry_price"])) /
                         float(row["tick_size"]) * float(row["tick_value_per_lot"]) *
                         float(row["volume_lots"]) * direction)
                unrealized += gross - float(row["commission_per_lot"]) * float(row["volume_lots"])
            if missing:
                raise ValueError("Open positions lack fresh mark prices; risk cannot be verified")
            if realized + unrealized <= -daily_loss_limit:
                raise ValueError("Daily realized plus unrealized loss limit reached")
            if open_risk + float(position["estimated_loss"]) > portfolio_risk_limit:
                raise ValueError("Aggregate open-position risk would exceed 2% of current equity")
            db.execute("""
                INSERT INTO paper_positions
                (id,symbol,side,volume_lots,entry_price,stop_price,target_price,
                 tick_size,tick_value_per_lot,commission_per_lot,risk_budget,
                 cycle_key,
                 estimated_loss,status,opened_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (position_id, position["symbol"], position["side"], position["volume_lots"],
                  position["entry_price"], position["stop_price"], position["target_price"],
                  position["tick_size"], position["tick_value_per_lot"], position["commission_per_lot"],
                  position["risk_budget"], cycle_key, position["estimated_loss"], "open", now))
            self._event(db, "position_opened", position_id, {
                "symbol": position["symbol"], "side": position["side"],
                "volume_lots": position["volume_lots"], "entry_price": position["entry_price"],
                "stop_price": position["stop_price"], "risk_budget": position["risk_budget"],
                "estimated_loss": position["estimated_loss"],
            }, now)
            row = db.execute("SELECT * FROM paper_positions WHERE id=?", (position_id,)).fetchone()
        return self._serialize(row)

    def get_position(self, position_id):
        with self._db() as db:
            return self._serialize(db.execute(
                "SELECT * FROM paper_positions WHERE id=?", (position_id,)
            ).fetchone())

    def list_positions(self, status=None):
        with self._db() as db:
            if status:
                rows = db.execute(
                    "SELECT * FROM paper_positions WHERE status=? ORDER BY opened_at DESC", (status,)
                ).fetchall()
            else:
                rows = db.execute("SELECT * FROM paper_positions ORDER BY opened_at DESC").fetchall()
        return [self._serialize(row) for row in rows]

    def get_or_set_day_start_equity(self, utc_day, proposed_equity):
        """Persist the first operator-declared daily equity; later requests cannot raise it."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT day_start_equity FROM paper_daily_state WHERE utc_day=?", (utc_day,)
            ).fetchone()
            if row:
                return float(row["day_start_equity"])
            db.execute(
                "INSERT INTO paper_daily_state(utc_day,day_start_equity) VALUES(?,?)",
                (utc_day, float(proposed_equity)),
            )
            self._event(db, "daily_equity_baseline_set", utc_day,
                        {"operator_declared_equity": float(proposed_equity)}, datetime.now(timezone.utc).isoformat())
            return float(proposed_equity)

    def realized_pnl_since(self, iso_timestamp):
        with self._db() as db:
            row = db.execute(
                "SELECT COALESCE(SUM(realized_pnl),0) AS pnl FROM paper_positions "
                "WHERE status='closed' AND closed_at>=?", (iso_timestamp,)
            ).fetchone()
        return float(row["pnl"])

    def update_marks(self, marks, observed_at=None):
        """Persist operator/provider-supplied mark prices; this method does not fetch market data."""
        import re
        now = observed_at or datetime.now(timezone.utc).isoformat()
        with self._db() as db:
            for symbol, price in marks.items():
                normalized = symbol.strip().upper()
                if not re.fullmatch(r"[A-Z]{6}", normalized) or float(price) <= 0:
                    raise ValueError("marks require six-letter FX symbols and positive prices")
                db.execute(
                    "INSERT INTO paper_marks(symbol,mark_price,observed_at) VALUES(?,?,?) "
                    "ON CONFLICT(symbol) DO UPDATE SET mark_price=excluded.mark_price, observed_at=excluded.observed_at",
                    (normalized, float(price), now),
                )
                self._event(db, "mark_updated", normalized, {"mark_price": float(price)}, now)
        return now

    def risk_snapshot(self, day_start_iso, *, max_mark_age_seconds=60):
        now = datetime.now(timezone.utc)
        realized = self.realized_pnl_since(day_start_iso)
        open_positions = self.list_positions("open")
        unrealized = 0.0
        missing_or_stale = []
        open_risk = sum(float(p["estimated_loss"]) for p in open_positions)
        with self._db() as db:
            for position in open_positions:
                mark = db.execute(
                    "SELECT mark_price, observed_at FROM paper_marks WHERE symbol=?",
                    (position["symbol"],)
                ).fetchone()
                if not mark:
                    missing_or_stale.append(position["symbol"])
                    continue
                try:
                    age = (now - datetime.fromisoformat(mark["observed_at"])).total_seconds()
                except ValueError:
                    age = max_mark_age_seconds + 1
                if age < -5 or age > max_mark_age_seconds:
                    missing_or_stale.append(position["symbol"])
                    continue
                direction = 1 if position["side"] == "long" else -1
                gross = ((float(mark["mark_price"]) - float(position["entry_price"])) /
                         float(position["tick_size"]) * float(position["tick_value_per_lot"]) *
                         float(position["volume_lots"]) * direction)
                unrealized += gross - float(position["commission_per_lot"]) * float(position["volume_lots"])
        return {
            "realized_pnl": realized,
            "unrealized_pnl": unrealized if not missing_or_stale else None,
            "total_pnl": realized + unrealized if not missing_or_stale else None,
            "open_position_count": len(open_positions),
            "open_risk": open_risk,
            "mark_data_valid": not missing_or_stale,
            "missing_or_stale_symbols": sorted(set(missing_or_stale)),
        }

    def recent_events(self, limit=100):
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        with self._db() as db:
            rows = db.execute(
                "SELECT * FROM paper_events ORDER BY occurred_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._serialize(row) for row in rows]

    def integrity_report(self):
        """Return auditable SQLite and paper-ledger consistency checks."""
        with self._db() as db:
            sqlite_result = db.execute("PRAGMA integrity_check").fetchone()[0]
            invalid_positions = db.execute(
                "SELECT COUNT(*) FROM paper_positions WHERE volume_lots<=0 OR entry_price<=0 "
                "OR stop_price<=0 OR estimated_loss<0"
            ).fetchone()[0]
            duplicate_cycle_keys = db.execute(
                "SELECT COUNT(*) FROM (SELECT cycle_key FROM paper_positions "
                "WHERE cycle_key IS NOT NULL GROUP BY cycle_key HAVING COUNT(*)>1)"
            ).fetchone()[0]
            event_count = db.execute("SELECT COUNT(*) FROM paper_events").fetchone()[0]
            malformed_events = 0
            import json
            for row in db.execute("SELECT payload_json FROM paper_events"):
                try:
                    json.loads(row[0])
                except (TypeError, json.JSONDecodeError):
                    malformed_events += 1
        checks = {
            "sqlite_integrity": sqlite_result == "ok",
            "position_fields_valid": invalid_positions == 0,
            "cycle_keys_unique": duplicate_cycle_keys == 0,
            "event_payloads_valid": malformed_events == 0,
        }
        return {
            "status": "valid" if all(checks.values()) else "invalid",
            "checks": checks,
            "position_count": len(self.list_positions()),
            "event_count": event_count,
            "live_execution_enabled": False,
            "orders_submitted": 0,
        }

    def close_position(self, position_id, exit_price):
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM paper_positions WHERE id=?", (position_id,)).fetchone()
            if not row:
                db.rollback()
                return None
            if row["status"] != "open":
                db.rollback()
                raise ValueError("Paper position is already closed")
            direction = 1 if row["side"] == "long" else -1
            gross = ((exit_price-row["entry_price"])/row["tick_size"] *
                     row["tick_value_per_lot"]*row["volume_lots"]*direction)
            commission = row["commission_per_lot"]*row["volume_lots"]
            pnl = gross-commission
            now = datetime.now(timezone.utc).isoformat()
            db.execute(
                "UPDATE paper_positions SET status='closed',closed_at=?,exit_price=?,realized_pnl=? "
                "WHERE id=? AND status='open'",
                (now,exit_price,pnl,position_id)
            )
            self._event(db, "position_closed", position_id,
                        {"exit_price": float(exit_price), "realized_pnl": float(pnl)}, now)
            updated = db.execute("SELECT * FROM paper_positions WHERE id=?", (position_id,)).fetchone()
        return self._serialize(updated)
