"""Exness MT5 gateway.

Read-only account/market access is supported. Demo order submission is opt-in and
requires the terminal itself to report a DEMO account on an Exness server.
REAL accounts are rejected unconditionally. This module never enables live orders.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class MT5GatewayError(RuntimeError):
    pass


class LiveExecutionDisabled(MT5GatewayError):
    pass


class DemoExecutionDisabled(MT5GatewayError):
    pass


class ExnessMT5Gateway:
    def __init__(self, mt5_module=None, *, enable_demo_orders: bool | None = None,
                 journal_path: str | None = None):
        self._mt5 = mt5_module
        self.enable_demo_orders = (
            os.getenv("MT5_ENABLE_DEMO_ORDERS", "false").lower() in {"1", "true", "yes"}
            if enable_demo_orders is None else enable_demo_orders
        )
        self.journal_path = journal_path or os.getenv(
            "MT5_ORDER_JOURNAL_PATH", ".data/mt5_orders.sqlite3"
        )
        Path(self.journal_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.journal_path) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS order_requests (
                    client_order_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    broker_ticket INTEGER,
                    updated_at TEXT NOT NULL
                )
            """)

    @property
    def mt5(self):
        if self._mt5 is None:
            try:
                import MetaTrader5 as mt5
            except ImportError as exc:
                raise MT5GatewayError(
                    "MetaTrader5 Python package is unavailable. Install it on the Windows "
                    "machine running the Exness MT5 terminal; it is not supported in Linux containers."
                ) from exc
            self._mt5 = mt5
        return self._mt5

    def connect(self) -> dict[str, Any]:
        """Connect using environment credentials and reject every non-Exness/demo account."""
        login = os.getenv("MT5_ACCOUNT_LOGIN", "").strip()
        password = os.getenv("MT5_ACCOUNT_PASSWORD", "")
        server = os.getenv("MT5_ACCOUNT_SERVER", "").strip()
        terminal_path = os.getenv("MT5_TERMINAL_PATH", "").strip() or None
        if not login or not password or not server:
            raise MT5GatewayError("Set MT5_ACCOUNT_LOGIN, MT5_ACCOUNT_PASSWORD and MT5_ACCOUNT_SERVER")
        if "exness" not in server.lower():
            raise MT5GatewayError("Configured MT5 server does not identify as Exness")
        try:
            login_number = int(login)
        except ValueError as exc:
            raise MT5GatewayError("MT5_ACCOUNT_LOGIN must be numeric") from exc
        initialized = self.mt5.initialize(
            path=terminal_path, login=login_number, password=password, server=server,
            timeout=60000,
        )
        if not initialized:
            raise MT5GatewayError(f"MT5 initialize failed: {self.mt5.last_error()}")
        account = self.mt5.account_info()
        terminal = self.mt5.terminal_info()
        if account is None or terminal is None:
            self.mt5.shutdown()
            raise MT5GatewayError(f"MT5 account/terminal unavailable: {self.mt5.last_error()}")
        if not terminal.connected:
            self.mt5.shutdown()
            raise MT5GatewayError("MT5 terminal is not connected")
        if "exness" not in str(account.server).lower():
            self.mt5.shutdown()
            raise MT5GatewayError("Connected account server is not Exness")
        if account.trade_mode == self.mt5.ACCOUNT_TRADE_MODE_REAL:
            self.mt5.shutdown()
            raise LiveExecutionDisabled(
                "REAL Exness accounts are rejected. Olympus live order execution is not implemented."
            )
        if account.trade_mode != self.mt5.ACCOUNT_TRADE_MODE_DEMO:
            self.mt5.shutdown()
            raise MT5GatewayError("Only Exness DEMO accounts are accepted")
        return {
            "connected": True, "broker": "Exness", "mode": "demo",
            "login": int(account.login), "server": str(account.server),
            "currency": str(account.currency), "equity": float(account.equity),
            "balance": float(account.balance), "margin_free": float(account.margin_free),
            "trade_allowed": bool(terminal.trade_allowed),
            "demo_orders_enabled": self.enable_demo_orders,
            "live_execution_enabled": False,
        }

    def symbol_metadata(self, symbol: str) -> dict[str, Any]:
        self._require_demo_connection()
        info = self.mt5.symbol_info(symbol)
        if info is None:
            raise MT5GatewayError(f"Unknown MT5 symbol: {symbol}")
        if not info.visible and not self.mt5.symbol_select(symbol, True):
            raise MT5GatewayError(f"Could not select symbol {symbol}")
        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None or tick.bid <= 0 or tick.ask <= 0 or tick.ask < tick.bid:
            raise MT5GatewayError(f"Invalid or unavailable quote for {symbol}")
        return {
            "symbol": symbol, "description": str(info.description),
            "digits": int(info.digits), "point": float(info.point),
            "trade_tick_size": float(info.trade_tick_size),
            "trade_tick_value": float(info.trade_tick_value),
            "trade_contract_size": float(info.trade_contract_size),
            "volume_min": float(info.volume_min), "volume_max": float(info.volume_max),
            "volume_step": float(info.volume_step), "trade_mode": int(info.trade_mode),
            "bid": float(tick.bid), "ask": float(tick.ask),
            "spread": float(tick.ask - tick.bid),
            "time_msc": int(tick.time_msc),
        }

    def account_snapshot(self) -> dict[str, Any]:
        return self.connect()

    def _require_demo_connection(self):
        snapshot = self.connect()
        if snapshot["mode"] != "demo":
            raise LiveExecutionDisabled("Only demo account access is permitted")
        return snapshot

    @staticmethod
    def _floor_volume(raw: float, minimum: float, maximum: float, step: float) -> float:
        import math
        if min(raw, minimum, maximum, step) <= 0 or maximum < minimum:
            raise MT5GatewayError("Invalid MT5 volume constraints")
        steps = math.floor((min(raw, maximum) + 1e-12) / step)
        volume = round(steps * step, 8)
        if volume + 1e-12 < minimum:
            raise MT5GatewayError("Minimum MT5 volume exceeds the risk budget")
        return volume

    def submit_demo_order(self, *, client_order_id: str, symbol: str, side: str,
                          stop_loss: float, take_profit: float,
                          risk_fraction: float = 0.01, deviation_points: int = 20) -> dict[str, Any]:
        """Submit one risk-sized demo market order; live accounts are rejected in connect()."""
        if not self.enable_demo_orders:
            raise DemoExecutionDisabled(
                "Demo order submission is disabled. Set MT5_ENABLE_DEMO_ORDERS=true only "
                "after approving demo execution and verifying this terminal is a demo account."
            )
        if not client_order_id or len(client_order_id) > 64:
            raise MT5GatewayError("A unique client_order_id of 1-64 characters is required")
        if side not in {"buy", "sell"}:
            raise MT5GatewayError("side must be buy or sell")
        if not 0 < risk_fraction <= 0.01:
            raise MT5GatewayError("risk_fraction must be between 0 and 1%")
        if stop_loss <= 0 or take_profit <= 0 or deviation_points < 0:
            raise MT5GatewayError("Valid stop loss, take profit and deviation are required")

        snapshot = self._require_demo_connection()
        request_data = {
            "symbol": symbol, "side": side, "stop_loss": stop_loss,
            "take_profit": take_profit, "risk_fraction": risk_fraction,
        }
        with sqlite3.connect(self.journal_path, timeout=10) as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT status, broker_ticket FROM order_requests WHERE client_order_id=?",
                (client_order_id,),
            ).fetchone()
            if existing:
                raise MT5GatewayError(
                    f"Duplicate client_order_id; prior status={existing[0]}. "
                    "Never resubmit an uncertain request with the same or a new ID without reconciliation."
                )
            db.execute(
                "INSERT INTO order_requests(client_order_id,status,request_json,updated_at) VALUES(?,?,?,?)",
                (client_order_id, "pending", json.dumps(request_data, sort_keys=True),
                 datetime.now(timezone.utc).isoformat()),
            )

        mt5 = self.mt5
        info = mt5.symbol_info(symbol)
        if info is None:
            self._set_order_status(client_order_id, "rejected", None)
            raise MT5GatewayError(f"Unknown symbol {symbol}")
        if not info.visible and not mt5.symbol_select(symbol, True):
            self._set_order_status(client_order_id, "rejected", None)
            raise MT5GatewayError(f"Could not select symbol {symbol}")
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            self._set_order_status(client_order_id, "rejected", None)
            raise MT5GatewayError("No current quote")
        order_type = mt5.ORDER_TYPE_BUY if side == "buy" else mt5.ORDER_TYPE_SELL
        entry = float(tick.ask if side == "buy" else tick.bid)
        if (side == "buy" and (stop_loss >= entry or take_profit <= entry)) or (
            side == "sell" and (stop_loss <= entry or take_profit >= entry)
        ):
            self._set_order_status(client_order_id, "rejected", None)
            raise MT5GatewayError("Stop loss and take profit are on the wrong side of entry")
        account = mt5.account_info()
        if account is None or account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            self._set_order_status(client_order_id, "rejected", None)
            raise LiveExecutionDisabled("Account is not confirmed DEMO; refusing order")
        one_lot_loss = mt5.order_calc_profit(order_type, symbol, 1.0, entry, stop_loss)
        if one_lot_loss is None or one_lot_loss >= 0:
            self._set_order_status(client_order_id, "rejected", None)
            raise MT5GatewayError("Could not calculate a valid one-lot stop loss in account currency")
        risk_budget = float(account.equity) * risk_fraction
        raw_volume = risk_budget / abs(float(one_lot_loss))
        volume = self._floor_volume(raw_volume, float(info.volume_min),
                                   float(info.volume_max), float(info.volume_step))
        expected_loss = abs(float(mt5.order_calc_profit(order_type, symbol, volume, entry, stop_loss)))
        if expected_loss > risk_budget + 1e-8:
            self._set_order_status(client_order_id, "rejected", None)
            raise MT5GatewayError("Calculated volume exceeds the account-currency risk budget")
        margin = mt5.order_calc_margin(order_type, symbol, volume, entry)
        if margin is None or margin <= 0 or margin > float(account.margin_free) * 0.5:
            self._set_order_status(client_order_id, "rejected", None)
            raise MT5GatewayError("Insufficient free margin under the 50% free-margin reservation rule")
        request = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": volume,
            "type": order_type, "price": entry, "sl": stop_loss, "tp": take_profit,
            "deviation": deviation_points, "magic": 261128,
            "comment": f"OLYMPUS:{client_order_id[:20]}",
            "type_time": mt5.ORDER_TIME_GTC, "type_filling": info.filling_mode,
        }
        checked = mt5.order_check(request)
        if checked is None or checked.retcode != 0:
            self._set_order_status(client_order_id, "rejected", None)
            raise MT5GatewayError(f"MT5 order_check rejected request: {checked}")
        # The only order submission call in this gateway. It is unreachable for REAL accounts.
        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            self._set_order_status(client_order_id, "uncertain", None)
            raise MT5GatewayError(
                f"Demo order result is not confirmed DONE (retcode={getattr(result, 'retcode', None)}). "
                "Reconcile terminal orders before any retry."
            )
        self._set_order_status(client_order_id, "filled", int(result.order))
        return {
            "mode": "demo", "broker": "Exness", "symbol": symbol, "side": side,
            "volume_lots": volume, "entry_price": entry, "stop_loss": stop_loss,
            "take_profit": take_profit, "estimated_stop_loss_account_currency": expected_loss,
            "risk_budget_account_currency": risk_budget, "margin_reserved": float(margin),
            "broker_ticket": int(result.order), "client_order_id": client_order_id,
            "broker_order_sent": True, "live_execution_enabled": False,
        }

    def _set_order_status(self, client_order_id: str, status: str, ticket: int | None):
        with sqlite3.connect(self.journal_path, timeout=10) as db:
            db.execute(
                "UPDATE order_requests SET status=?,broker_ticket=?,updated_at=? WHERE client_order_id=?",
                (status, ticket, datetime.now(timezone.utc).isoformat(), client_order_id),
            )

    def submit_live_order(self, **_kwargs):
        raise LiveExecutionDisabled(
            "Live execution is not implemented or unlockable in this release. "
            "Olympus must pass demo, forward, risk, reconciliation and independent safety gates first."
        )

    def shutdown(self):
        if self._mt5 is not None:
            self._mt5.shutdown()
