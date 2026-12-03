"""Read-only Exness/MT5 instrument discovery and contract validation.

No order APIs are called. The adapter reads symbol specifications and live
quotes from an already-connected local MT5 terminal, then marks instruments
eligible for research only when required economics and quote checks pass.
"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from math import isfinite
from typing import Any


class InstrumentIntelligenceUnavailable(RuntimeError):
    """Raised when a trustworthy MT5 instrument snapshot cannot be obtained."""


_CURRENCY = re.compile(r"^[A-Z]{3}$")
_NON_FX_CODES = {"XAU", "XAG", "XPT", "XPD", "BTC", "ETH", "LTC", "BCH", "XRP", "SOL"}


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def _positive(value: Any) -> bool:
    number = _number(value)
    return number is not None and number > 0


class MT5InstrumentIntelligence:
    """Read-only discovery of FX symbols and their broker-specific economics."""

    def __init__(self, mt5_module=None, *, max_quote_age_seconds: float = 15.0):
        if not _positive(max_quote_age_seconds):
            raise ValueError("max_quote_age_seconds must be positive")
        self._mt5 = mt5_module
        self.max_quote_age_seconds = float(max_quote_age_seconds)

    def _module(self):
        if self._mt5 is not None:
            return self._mt5
        if sys.platform != "win32":
            raise InstrumentIntelligenceUnavailable(
                "The official MetaTrader5 Python package requires a local Windows terminal"
            )
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise InstrumentIntelligenceUnavailable(
                "MetaTrader5 Python package is not installed in this Windows environment"
            ) from exc
        self._mt5 = mt5
        return mt5

    def _connect(self, mt5):
        if not mt5.initialize():
            error = mt5.last_error() if hasattr(mt5, "last_error") else "unknown"
            raise InstrumentIntelligenceUnavailable(f"MT5 initialization failed: {error}")
        terminal = mt5.terminal_info()
        if terminal is None or not bool(getattr(terminal, "connected", False)):
            mt5.shutdown()
            raise InstrumentIntelligenceUnavailable("MT5 terminal is not connected to its broker")
        return terminal

    @staticmethod
    def _is_fx(info) -> bool:
        base = str(getattr(info, "currency_base", "") or "").upper()
        quote = str(getattr(info, "currency_profit", "") or "").upper()
        return bool(_CURRENCY.fullmatch(base) and _CURRENCY.fullmatch(quote) and base != quote and base not in _NON_FX_CODES and quote not in _NON_FX_CODES)

    def _inspect(self, mt5, info, now: datetime) -> dict:
        name = str(getattr(info, "name", "") or "")
        base = str(getattr(info, "currency_base", "") or "").upper()
        quote_currency = str(getattr(info, "currency_profit", "") or "").upper()
        reasons = []

        point = _number(getattr(info, "point", None))
        digits = getattr(info, "digits", None)
        tick_size = _number(getattr(info, "trade_tick_size", None))
        tick_value_loss = _number(getattr(info, "trade_tick_value_loss", None))
        tick_value = _number(getattr(info, "trade_tick_value", None))
        # A broker may omit the loss-side field. Expose the generic value for
        # diagnostics, but block eligibility: risk sizing needs validated
        # loss-side economics rather than an assumed symmetric tick value.
        tick_value_source = "loss_side"
        if not _positive(tick_value_loss):
            tick_value_loss = tick_value
            tick_value_source = "generic_fallback"
        contract_size = _number(getattr(info, "trade_contract_size", None))
        volume_min = _number(getattr(info, "volume_min", None))
        volume_max = _number(getattr(info, "volume_max", None))
        volume_step = _number(getattr(info, "volume_step", None))
        trade_mode = getattr(info, "trade_mode", None)
        disabled_mode = getattr(mt5, "SYMBOL_TRADE_MODE_DISABLED", 0)

        if not name:
            reasons.append("missing_symbol_name")
        if not _CURRENCY.fullmatch(base) or not _CURRENCY.fullmatch(quote_currency) or base == quote_currency:
            reasons.append("invalid_fx_currency_metadata")
        if not _positive(point):
            reasons.append("invalid_point")
        if not isinstance(digits, int) or isinstance(digits, bool) or digits < 0:
            reasons.append("invalid_digits")
        if not _positive(tick_size):
            reasons.append("invalid_trade_tick_size")
        if not _positive(tick_value_loss):
            reasons.append("invalid_loss_tick_value")
        elif tick_value_source == "generic_fallback":
            reasons.append("loss_side_tick_value_unavailable_generic_fallback_only")
        if not _positive(contract_size):
            reasons.append("invalid_contract_size")
        if not _positive(volume_min) or not _positive(volume_step) or not _positive(volume_max):
            reasons.append("invalid_volume_constraints")
        elif volume_max < volume_min or volume_step > volume_max:
            reasons.append("inconsistent_volume_constraints")
        if trade_mode is None or trade_mode == disabled_mode:
            reasons.append("symbol_not_tradable")

        tick = mt5.symbol_info_tick(name) if name else None
        # Compare against a clock sample taken after the terminal quote read;
        # otherwise a newly returned millisecond timestamp can look "future"
        # relative to the earlier catalogue-capture timestamp.
        quote_check_time = datetime.now(timezone.utc)
        bid = _number(getattr(tick, "bid", None)) if tick is not None else None
        ask = _number(getattr(tick, "ask", None)) if tick is not None else None
        tick_time = getattr(tick, "time_msc", None) if tick is not None else None
        if not _positive(bid) or not _positive(ask) or ask < bid:
            reasons.append("invalid_or_missing_quote")
            quote_age = None
            spread_price = None
            spread_pips = None
        else:
            if not _positive(tick_time):
                tick_seconds = _number(getattr(tick, "time", None))
                tick_time = tick_seconds * 1000 if tick_seconds else None
            if not _positive(tick_time):
                quote_age = None
                reasons.append("missing_quote_timestamp")
            else:
                quote_dt = datetime.fromtimestamp(float(tick_time) / 1000, tz=timezone.utc)
                quote_age = (quote_check_time - quote_dt).total_seconds()
                if quote_age < 0 or quote_age > self.max_quote_age_seconds:
                    reasons.append("stale_or_future_quote")
            spread_price = ask - bid
            pip_size = point * 10 if isinstance(digits, int) and digits in (3, 5) and point else point
            spread_pips = spread_price / pip_size if pip_size and pip_size > 0 else None
            if spread_pips is None or not isfinite(spread_pips):
                reasons.append("spread_unavailable")

        pip_size = point * 10 if point and isinstance(digits, int) and digits in (3, 5) else point
        return {
            "symbol": name,
            "asset_class": "forex",
            "currency_base": base,
            "currency_profit": quote_currency,
            "currency_margin": str(getattr(info, "currency_margin", "") or ""),
            "digits": digits if isinstance(digits, int) else None,
            "point": point,
            "pip_size": pip_size,
            "trade_tick_size": tick_size,
            "trade_tick_value_loss": tick_value_loss,
            "tick_value_source": tick_value_source if _positive(tick_value_loss) else None,
            "trade_contract_size": contract_size,
            "volume_min": volume_min,
            "volume_max": volume_max,
            "volume_step": volume_step,
            "trade_mode": trade_mode,
            "bid": bid,
            "ask": ask,
            "spread_price": spread_price,
            "spread_pips": spread_pips,
            "quote_age_seconds": round(quote_age, 3) if quote_age is not None else None,
            "quote_timestamp_source": "MT5_symbol_info_tick",
            "research_eligible": not reasons,
            "live_execution_enabled": False,
            "orders_submitted": 0,
            "validation_errors": reasons,
        }

    def discover_fx(self) -> dict:
        """Return broker-listed FX instruments and fail-closed eligibility."""
        mt5 = self._module()
        terminal = self._connect(mt5)
        now = datetime.now(timezone.utc)
        try:
            symbols = mt5.symbols_get()
            if symbols is None:
                raise InstrumentIntelligenceUnavailable("MT5 symbol catalogue query failed")
            fx_symbols = [item for item in symbols if self._is_fx(item)]
            instruments = [self._inspect(mt5, item, now) for item in fx_symbols]
            instruments.sort(key=lambda item: item["symbol"])
            eligible = sum(1 for item in instruments if item["research_eligible"])
            return {
                "provider": "metatrader5_local_terminal",
                "broker_company": str(getattr(terminal, "company", "") or ""),
                "broker_server": str(getattr(terminal, "name", "") or ""),
                "captured_at": now.isoformat(),
                "asset_class": "forex",
                "symbol_count": len(instruments),
                "research_eligible_count": eligible,
                "blocked_count": len(instruments) - eligible,
                "instruments": instruments,
                "catalogue_complete": True,
                "portfolio_evidence_verified": False,
                "research_only": True,
                "live_execution_enabled": False,
                "orders_submitted": 0,
            }
        finally:
            mt5.shutdown()

    def inspect_symbol(self, symbol: str) -> dict:
        """Inspect one exact broker symbol, including suffix-bearing names."""
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be a non-empty exact broker symbol")
        mt5 = self._module()
        terminal = self._connect(mt5)
        now = datetime.now(timezone.utc)
        try:
            info = mt5.symbol_info(symbol.strip())
            if info is None:
                raise InstrumentIntelligenceUnavailable(
                    f"Broker symbol {symbol!r} was not found in the MT5 catalogue"
                )
            if not self._is_fx(info):
                raise InstrumentIntelligenceUnavailable(
                    f"Broker symbol {symbol!r} does not expose valid FX currency metadata"
                )
            return self._inspect(mt5, info, now)
        finally:
            mt5.shutdown()
