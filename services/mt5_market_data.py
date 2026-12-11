"""Read-only Exness MT5 quote and closed-candle data adapter."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from math import isfinite
from typing import Any


class MT5MarketDataUnavailable(RuntimeError):
    """Raised when local MT5 market data cannot be trusted."""


_TIMEFRAMES = {
    "M1": ("TIMEFRAME_M1", 60),
    "M5": ("TIMEFRAME_M5", 300),
    "M15": ("TIMEFRAME_M15", 900),
    "M30": ("TIMEFRAME_M30", 1800),
    "H1": ("TIMEFRAME_H1", 3600),
    "H4": ("TIMEFRAME_H4", 14400),
    "D1": ("TIMEFRAME_D1", 86400),
}


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


class MT5MarketDataProvider:
    """Fetches quotes and completed OHLCV bars from an existing MT5 session.

    Candle retrieval starts at position 1, excluding the currently forming bar.
    The adapter has no order, login, symbol-selection, or position mutation API.
    """

    def __init__(self, mt5_module=None, *, max_quote_age_seconds: float = 15.0):
        if _finite(max_quote_age_seconds) is None or max_quote_age_seconds <= 0:
            raise ValueError("max_quote_age_seconds must be positive")
        self._mt5 = mt5_module
        self.max_quote_age_seconds = float(max_quote_age_seconds)

    def _module(self):
        if self._mt5 is not None:
            return self._mt5
        if sys.platform != "win32":
            raise MT5MarketDataUnavailable(
                "The official MetaTrader5 Python package requires a local Windows terminal"
            )
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise MT5MarketDataUnavailable(
                "MetaTrader5 Python package is not installed in this Windows environment"
            ) from exc
        self._mt5 = mt5
        return mt5

    @staticmethod
    def _connect(mt5):
        if not mt5.initialize():
            error = mt5.last_error() if hasattr(mt5, "last_error") else "unknown"
            raise MT5MarketDataUnavailable(f"MT5 initialization failed: {error}")
        terminal = mt5.terminal_info()
        if terminal is None or not bool(getattr(terminal, "connected", False)):
            mt5.shutdown()
            raise MT5MarketDataUnavailable("MT5 terminal is not connected to its broker")
        return terminal

    def quote(self, symbol: str) -> dict:
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be an exact non-empty broker symbol")
        mt5 = self._module()
        terminal = self._connect(mt5)
        try:
            exact_symbol = symbol.strip()
            info = mt5.symbol_info(exact_symbol)
            tick = mt5.symbol_info_tick(exact_symbol)
            retrieved = datetime.now(timezone.utc)
            if info is None or tick is None:
                raise MT5MarketDataUnavailable(f"Quote or symbol metadata unavailable for {exact_symbol}")
            bid, ask = _finite(getattr(tick, "bid", None)), _finite(getattr(tick, "ask", None))
            stamp_ms = _finite(getattr(tick, "time_msc", None))
            if stamp_ms is None or stamp_ms <= 0:
                stamp = _finite(getattr(tick, "time", None))
                stamp_ms = stamp * 1000 if stamp is not None and stamp > 0 else None
            if bid is None or ask is None or bid <= 0 or ask < bid or stamp_ms is None:
                raise MT5MarketDataUnavailable("MT5 returned an invalid or incomplete quote")
            try:
                quote_time = datetime.fromtimestamp(stamp_ms / 1000, tz=timezone.utc)
            except (OverflowError, OSError, ValueError) as exc:
                raise MT5MarketDataUnavailable("MT5 returned an unrepresentable quote timestamp") from exc
            age = (retrieved - quote_time).total_seconds()
            fresh = 0 <= age <= self.max_quote_age_seconds
            quote_status = "fresh" if fresh else "future_timestamp" if age < 0 else "stale"
            return {
                "symbol": exact_symbol, "bid": bid, "ask": ask,
                "mid": (bid + ask) / 2, "spread_price": ask - bid,
                "timestamp": quote_time.isoformat(), "retrieved_at": retrieved.isoformat(),
                "quote_age_seconds": round(age, 3), "is_fresh": fresh,
                "quote_status": quote_status,
                "freshness_reason": "within_configured_age_limit" if fresh else
                    "quote_timestamp_is_in_the_future" if age < 0 else
                    "quote_exceeds_configured_age_limit",
                "max_quote_age_seconds": self.max_quote_age_seconds,
                "research_eligible": fresh, "source": "metatrader5_local_terminal",
                "broker_company": str(getattr(terminal, "company", "") or ""),
                "broker_server": str(getattr(terminal, "name", "") or ""),
                "read_only": True, "live_execution_enabled": False, "orders_submitted": 0,
            }
        finally:
            mt5.shutdown()

    def candles(self, symbol: str, timeframe: str = "M5", count: int = 500) -> dict:
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be an exact non-empty broker symbol")
        if timeframe not in _TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe; choose one of {', '.join(_TIMEFRAMES)}")
        if isinstance(count, bool) or not isinstance(count, int) or not 10 <= count <= 5000:
            raise ValueError("count must be an integer between 10 and 5000")
        mt5 = self._module()
        terminal = self._connect(mt5)
        try:
            exact_symbol = symbol.strip()
            if mt5.symbol_info(exact_symbol) is None:
                raise MT5MarketDataUnavailable(f"Broker symbol {exact_symbol!r} was not found")
            timeframe_constant, seconds = _TIMEFRAMES[timeframe]
            mt5_timeframe = getattr(mt5, timeframe_constant, None)
            if mt5_timeframe is None:
                raise MT5MarketDataUnavailable(f"MT5 timeframe constant {timeframe_constant} unavailable")
            # Position 0 is the still-forming candle; start at 1 for closed bars.
            raw = mt5.copy_rates_from_pos(exact_symbol, mt5_timeframe, 1, count)
            if raw is None or len(raw) == 0:
                raise MT5MarketDataUnavailable("MT5 returned no historical candles")
            bars, timestamps, errors = [], [], []
            for row in raw:
                try:
                    ts = int(row["time"])
                    o, h, low, close = (_finite(row[key]) for key in ("open", "high", "low", "close"))
                    volume = _finite(row["tick_volume"])
                except (KeyError, TypeError, ValueError, IndexError):
                    errors.append("malformed_candle")
                    continue
                if ts <= 0 or any(v is None or v <= 0 for v in (o, h, low, close)):
                    errors.append("invalid_ohlc_or_timestamp")
                    continue
                if h < max(o, close) or low > min(o, close) or h < low:
                    errors.append("invalid_ohlc_range")
                    continue
                if volume is None or volume < 0:
                    errors.append("invalid_tick_volume")
                    continue
                timestamps.append(ts)
                dtype = getattr(row, "dtype", None)
                field_names = getattr(dtype, "names", None) or ()
                bars.append({
                    "timestamp": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                    "time_unix": ts, "open": o, "high": h, "low": low,
                    "close": close, "tick_volume": int(volume),
                    "spread_points": int(row["spread"]) if "spread" in field_names else (int(row.get("spread", 0)) if isinstance(row, dict) and "spread" in row else None),
                })
            if not bars:
                raise MT5MarketDataUnavailable("No valid completed candles remained after validation")
            if timestamps != sorted(timestamps):
                errors.append("out_of_order_candles")
            if len(set(timestamps)) != len(timestamps):
                errors.append("duplicate_candle_timestamps")
            ordered = sorted(set(timestamps))
            gaps = sum(1 for left, right in zip(ordered, ordered[1:]) if right - left > seconds * 1.5)
            captured_at = datetime.now(timezone.utc)
            latest_timestamp = max(ordered) if ordered else None
            latest_age = (captured_at - datetime.fromtimestamp(latest_timestamp, tz=timezone.utc)).total_seconds() if latest_timestamp else None
            freshness_limits = {"M1": 180, "M5": 900, "M15": 2700, "M30": 5400,
                                "H1": 10800, "H4": 43200, "D1": 259200}
            max_history_age = freshness_limits[timeframe]
            history_fresh = latest_age is not None and 0 <= latest_age <= max_history_age
            return {
                "symbol": exact_symbol, "timeframe": timeframe,
                "interval_seconds": seconds, "requested_count": count,
                "returned_count": len(bars), "bars": bars,
                "gap_count": gaps, "validation_errors": sorted(set(errors)),
                "latest_candle_timestamp": datetime.fromtimestamp(latest_timestamp, tz=timezone.utc).isoformat() if latest_timestamp else None,
                "latest_candle_age_seconds": round(latest_age, 3) if latest_age is not None else None,
                "max_history_age_seconds": max_history_age,
                "history_fresh": history_fresh,
                "history_freshness_reason": "within_configured_age_limit" if history_fresh else
                    "future_candle_timestamp" if latest_age is not None and latest_age < 0 else
                    "latest_completed_candle_is_stale_or_missing",
                "data_quality": "valid_with_time_gaps" if gaps and not errors else
                    "valid" if not errors else "degraded",
                "source": "metatrader5_local_terminal",
                "broker_company": str(getattr(terminal, "company", "") or ""),
                "broker_server": str(getattr(terminal, "name", "") or ""),
                "captured_at": captured_at.isoformat(),
                "closed_candles_only": True, "read_only": True,
                "live_execution_enabled": False, "orders_submitted": 0,
            }
        finally:
            mt5.shutdown()
