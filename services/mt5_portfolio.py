"""Read-only MetaTrader 5 portfolio intelligence; never submits trade requests."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any


class MT5Unavailable(RuntimeError):
    """Raised when a trusted local MT5 terminal snapshot cannot be obtained."""


class MT5PortfolioProvider:
    """Reads an already logged-in desktop MT5 terminal.

    This adapter intentionally exposes no login, order, modify, close, or delete
    methods. Credentials stay in the user's MT5 terminal, not Olympus config.
    """

    def __init__(self, mt5_module=None, db_path: str = "data/portfolio.sqlite3"):
        self._mt5 = mt5_module
        self.db_path = db_path

    def _module(self):
        if self._mt5 is not None:
            return self._mt5
        if sys.platform != "win32":
            raise MT5Unavailable("The official MetaTrader5 Python package requires the local Windows terminal")
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise MT5Unavailable("MetaTrader5 Python package is not installed in this Windows environment") from exc
        self._mt5 = mt5
        return mt5

    def status(self) -> dict:
        return {
            "provider": "metatrader5_local_terminal",
            "enabled": True,
            "read_only": True,
            "connection": "not_checked",
            "account_snapshot_available": False,
            "live_execution_enabled": False,
            "orders_submitted": 0,
        }

    def _connect(self, mt5):
        if not mt5.initialize():
            error = mt5.last_error() if hasattr(mt5, "last_error") else "unknown"
            raise MT5Unavailable(f"MT5 terminal initialization failed: {error}")
        terminal = mt5.terminal_info()
        if terminal is None or not bool(getattr(terminal, "connected", False)):
            mt5.shutdown()
            raise MT5Unavailable("MT5 terminal is not connected to its broker server")
        account = mt5.account_info()
        if account is None:
            mt5.shutdown()
            raise MT5Unavailable("MT5 account information is unavailable")
        return terminal, account

    @staticmethod
    def _finite_positive(value):
        try:
            number = float(value)
            return number > 0 and number < float("inf")
        except (TypeError, ValueError):
            return False

    def _record_equity(self, account_key: str, equity: float, now: datetime) -> dict:
        path = Path(self.db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        day = now.strftime("%Y-%m-%d")
        week = now.strftime("%G-W%V")
        with sqlite3.connect(str(path), timeout=10) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS equity_observations(
                id INTEGER PRIMARY KEY AUTOINCREMENT, account_key TEXT NOT NULL,
                observed_at TEXT NOT NULL, utc_day TEXT NOT NULL, utc_week TEXT NOT NULL,
                equity REAL NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_equity_period ON equity_observations(account_key,utc_day,utc_week)")
            row = db.execute(
                "SELECT MAX(equity), MIN(observed_at) FROM equity_observations WHERE account_key=? AND utc_day=?",
                (account_key, day)).fetchone()
            daily_peak = max(equity, float(row[0]) if row and row[0] is not None else equity)
            first_day = row[1] if row else None
            row = db.execute(
                "SELECT MAX(equity), MIN(observed_at) FROM equity_observations WHERE account_key=? AND utc_week=?",
                (account_key, week)).fetchone()
            weekly_peak = max(equity, float(row[0]) if row and row[0] is not None else equity)
            first_week = row[1] if row else None
            db.execute("INSERT INTO equity_observations(account_key,observed_at,utc_day,utc_week,equity) VALUES(?,?,?,?,?)",
                       (account_key, now.isoformat(), day, week, equity))
        # Coverage is only complete when the monitor has observed the full UTC
        # period and no sampling gap exceeded the configured tolerance. It is
        # never represented as broker-side historical equity.
        day_start = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        iso_year, iso_week = int(week[:4]), int(week[-2:])
        week_start = datetime.fromisocalendar(iso_year, iso_week, 1).replace(tzinfo=timezone.utc)
        with sqlite3.connect(str(path), timeout=10) as db:
            daily_rows = db.execute(
                "SELECT observed_at FROM equity_observations WHERE account_key=? AND utc_day=? ORDER BY observed_at",
                (account_key, day)).fetchall()
            weekly_rows = db.execute(
                "SELECT observed_at FROM equity_observations WHERE account_key=? AND utc_week=? ORDER BY observed_at",
                (account_key, week)).fetchall()
        daily_coverage = self._period_coverage([row[0] for row in daily_rows], day_start, now)
        weekly_coverage = self._period_coverage([row[0] for row in weekly_rows], week_start, now)
        return {
            "observed_daily_peak_equity": daily_peak,
            "observed_weekly_peak_equity": weekly_peak,
            "daily_drawdown_since_first_observation": max(0.0, (daily_peak-equity)/daily_peak) if daily_peak else None,
            "weekly_drawdown_since_first_observation": max(0.0, (weekly_peak-equity)/weekly_peak) if weekly_peak else None,
            "history_scope": "olympus_observed_samples_only",
            "complete_broker_period_history": False,
            "daily_observation_coverage": daily_coverage,
            "weekly_observation_coverage": weekly_coverage,
            "portfolio_evidence_verified": False,
        }

    @staticmethod
    def _period_coverage(observed_at: list[str], period_start: datetime, now: datetime,
                         *, max_gap_seconds: float = 90.0) -> dict:
        """Assess whether Olympus sampled the full UTC period without long gaps.

        This is observed-process coverage, not broker-side historical equity.
        """
        parsed = []
        for value in observed_at:
            try:
                stamp = datetime.fromisoformat(value)
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                parsed.append(stamp.astimezone(timezone.utc))
            except (TypeError, ValueError):
                continue
        parsed = sorted(set(parsed))
        gaps = [(right-left).total_seconds() for left, right in zip(parsed, parsed[1:])]
        max_gap = max(gaps, default=0.0)
        first = parsed[0] if parsed else None
        last = parsed[-1] if parsed else None
        starts_on_time = first is not None and (first-period_start).total_seconds() <= max_gap_seconds
        current_through = last is not None and (now-last).total_seconds() <= max_gap_seconds
        no_monitoring_gaps = bool(parsed) and max_gap <= max_gap_seconds
        complete = starts_on_time and current_through and no_monitoring_gaps
        return {
            "complete_observed_coverage": complete,
            "sample_count": len(parsed),
            "first_observation": first.isoformat() if first else None,
            "last_observation": last.isoformat() if last else None,
            "max_observation_gap_seconds": max_gap if parsed else None,
            "max_allowed_gap_seconds": max_gap_seconds,
            "history_scope": "olympus_observed_samples_only",
        }

    def snapshot(self) -> dict:
        mt5 = self._module()
        terminal, account = self._connect(mt5)
        now = datetime.now(timezone.utc)
        try:
            required = ("balance", "equity", "margin", "margin_free", "currency", "server", "company", "login")
            if any(not hasattr(account, field) for field in required):
                raise MT5Unavailable("MT5 account response is missing required fields")
            balance, equity = float(account.balance), float(account.equity)
            if not self._finite_positive(balance) or not self._finite_positive(equity):
                raise MT5Unavailable("MT5 returned invalid balance or equity")
            positions = mt5.positions_get()
            if positions is None:
                raise MT5Unavailable("MT5 open-position query failed")
            identity = "|".join((str(account.server), str(account.company), str(account.currency), str(account.login)))
            account_key = hashlib.sha256(identity.encode()).hexdigest()
            position_rows, open_risk = [], 0.0
            risk_complete = True
            for position in positions:
                symbol = str(getattr(position, "symbol", ""))
                volume = float(getattr(position, "volume", 0))
                entry = float(getattr(position, "price_open", 0))
                stop = float(getattr(position, "sl", 0))
                kind = int(getattr(position, "type", -1))
                if kind not in {getattr(mt5, "POSITION_TYPE_BUY", 0), getattr(mt5, "POSITION_TYPE_SELL", 1)} or not symbol or not self._finite_positive(volume) or not self._finite_positive(entry) or not self._finite_positive(stop):
                    risk_complete = False
                    position_rows.append({"symbol": symbol or "unknown", "risk_status": "missing_or_invalid_stop_or_position_data"})
                    continue
                order_type = getattr(mt5, "ORDER_TYPE_BUY", 0) if kind == getattr(mt5, "POSITION_TYPE_BUY", 0) else getattr(mt5, "ORDER_TYPE_SELL", 1)
                pnl_at_stop = mt5.order_calc_profit(order_type, symbol, volume, entry, stop)
                if pnl_at_stop is None or not isfinite(float(pnl_at_stop)) or float(pnl_at_stop) >= 0:
                    risk_complete = False
                    position_rows.append({"symbol": symbol, "volume": volume, "risk_status": "stop_loss_risk_unverifiable"})
                    continue
                risk_amount = abs(float(pnl_at_stop))
                open_risk += risk_amount
                position_rows.append({
                    "symbol": symbol, "side": "buy" if kind == getattr(mt5, "POSITION_TYPE_BUY", 0) else "sell",
                    "volume": volume, "entry_price": entry, "stop_loss": stop,
                    "floating_profit": float(getattr(position, "profit", 0.0)),
                    "risk_amount_account_currency": risk_amount, "risk_status": "calculated",
                })
            history = self._record_equity(account_key, equity, now)
            open_risk_fraction = open_risk / equity if risk_complete else None
            return {
                "provider": "metatrader5_local_terminal", "source_timestamp": now.isoformat(),
                "terminal": {"connected": True, "company": str(account.company), "server": str(account.server),
                             "build": getattr(terminal, "build", None)},
                "account": {"currency": str(account.currency), "balance": balance, "equity": equity,
                            "floating_profit": float(getattr(account, "profit", 0.0)),
                            "margin": float(account.margin), "free_margin": float(account.margin_free),
                            "margin_level": getattr(account, "margin_level", None)},
                "positions": position_rows, "open_positions_count": len(positions),
                "open_risk_amount": open_risk if risk_complete else None,
                "open_risk_fraction": open_risk_fraction,
                "position_risk_complete": risk_complete,
                "drawdown_history": history,
                "portfolio_evidence_verified": False,
                "verification_note": "Observed equity history is not a complete broker-side daily/weekly history; risk gate remains blocked until continuous period accounting and reconciliation are validated.",
                "read_only": True, "live_execution_enabled": False, "orders_submitted": 0,
            }
        finally:
            mt5.shutdown()


portfolio_provider = MT5PortfolioProvider()
