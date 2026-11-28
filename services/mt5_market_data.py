"""Read-only Exness MT5 historical candle adapter.

The adapter accepts only the configured Olympus FX universe, reads completed bars,
normalizes MT5 UTC epoch timestamps, and never submits orders.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Callable

from core.market_intelligence import build_mtf_snapshots

TIMEFRAME_MINUTES = {"M15": 15, "H1": 60, "H4": 240}
TIMEFRAME_ATTRIBUTES = {
    "M15": "TIMEFRAME_M15",
    "H1": "TIMEFRAME_H1",
    "H4": "TIMEFRAME_H4",
}
DEFAULT_SYMBOL_MAP = {"EURUSD": "EURUSD", "GBPUSD": "GBPUSD"}


class MT5MarketDataError(RuntimeError):
    pass


class MT5MarketDataService:
    """Fetch completed candles from an already-configured Exness demo gateway."""

    def __init__(self, gateway, *, symbol_map: dict[str, str] | None = None,
                 clock: Callable[[], datetime] | None = None):
        self.gateway = gateway
        self.symbol_map = dict(symbol_map or DEFAULT_SYMBOL_MAP)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        if set(self.symbol_map) != set(DEFAULT_SYMBOL_MAP):
            raise ValueError("Symbol map must explicitly configure EURUSD and GBPUSD")
        if any(not isinstance(v, str) or not v.strip() for v in self.symbol_map.values()):
            raise ValueError("Every configured MT5 symbol must be a non-empty string")
        if len(set(self.symbol_map.values())) != len(self.symbol_map):
            raise ValueError("MT5 symbol mapping must be one-to-one; ambiguous mappings are rejected")

    def _connected_mt5(self):
        snapshot = self.gateway.connect()
        if snapshot.get("broker") != "Exness" or snapshot.get("mode") != "demo":
            raise MT5MarketDataError("Only a confirmed Exness DEMO connection is permitted")
        return self.gateway.mt5

    def fetch_completed_candles(self, logical_symbol: str, timeframe: str,
                                count: int = 500) -> dict:
        logical_symbol = logical_symbol.upper()
        if logical_symbol not in self.symbol_map:
            raise MT5MarketDataError("Symbol is outside the approved EURUSD/GBPUSD universe")
        if timeframe not in TIMEFRAME_MINUTES:
            raise MT5MarketDataError("Timeframe must be M15, H1, or H4")
        if not isinstance(count, int) or isinstance(count, bool) or not 50 <= count <= 5000:
            raise MT5MarketDataError("Candle count must be an integer from 50 to 5000")

        mt5 = self._connected_mt5()
        broker_symbol = self.symbol_map[logical_symbol]
        info = mt5.symbol_info(broker_symbol)
        if info is None:
            raise MT5MarketDataError(
                f"Configured MT5 symbol '{broker_symbol}' was not found. "
                "Set the exact Exness symbol mapping; automatic suffix guessing is disabled."
            )
        if not info.visible and not mt5.symbol_select(broker_symbol, True):
            raise MT5MarketDataError(f"MT5 could not select symbol '{broker_symbol}'")

        timeframe_constant = getattr(mt5, TIMEFRAME_ATTRIBUTES[timeframe], None)
        if timeframe_constant is None:
            raise MT5MarketDataError(f"MT5 package does not expose {TIMEFRAME_ATTRIBUTES[timeframe]}")

        # MT5 position 0 is the currently-forming bar. Start at 1 to request closed bars only.
        rates = mt5.copy_rates_from_pos(broker_symbol, timeframe_constant, 1, count)
        if rates is None:
            raise MT5MarketDataError(f"MT5 returned no rates: {mt5.last_error()}")
        if len(rates) == 0:
            raise MT5MarketDataError("MT5 returned an empty candle series")

        now = self.clock()
        if now.tzinfo is None:
            raise MT5MarketDataError("Clock must return a timezone-aware datetime")
        now = now.astimezone(timezone.utc)
        duration = timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
        candles = []
        previous = None
        for index, row in enumerate(rates):
            try:
                stamp = datetime.fromtimestamp(int(row["time"]), tz=timezone.utc)
                candle = {
                    "timestamp": stamp,
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "tick_volume": int(row["tick_volume"]),
                    "spread_points": int(row["spread"]),
                    "real_volume": int(row["real_volume"]),
                }
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise MT5MarketDataError(f"Malformed MT5 candle at index {index}") from exc
            values = (candle["open"], candle["high"], candle["low"], candle["close"])
            if any(v <= 0 for v in values):
                raise MT5MarketDataError(f"Non-positive OHLC in MT5 candle at index {index}")
            if candle["high"] < max(candle["open"], candle["close"]) or (
                candle["low"] > min(candle["open"], candle["close"])
            ) or candle["high"] < candle["low"]:
                raise MT5MarketDataError(f"Invalid OHLC geometry in MT5 candle at index {index}")
            if candle["tick_volume"] < 0 or candle["spread_points"] < 0 or candle["real_volume"] < 0:
                raise MT5MarketDataError(f"Negative volume/spread in MT5 candle at index {index}")
            if previous is not None and stamp <= previous:
                raise MT5MarketDataError("MT5 candle timestamps are not strictly increasing")
            previous = stamp
            # Defensive second check: discard any bar that has not fully elapsed.
            if stamp + duration <= now:
                candles.append(candle)

        if not candles:
            raise MT5MarketDataError("No fully completed candles are available")
        return {
            "broker": "Exness",
            "platform": "MT5",
            "account_mode": "demo",
            "logical_symbol": logical_symbol,
            "broker_symbol": broker_symbol,
            "timeframe": timeframe,
            "source": "mt5_copy_rates_from_pos",
            "timestamp_timezone": "UTC",
            "observed_at": now.isoformat(),
            "requested_count": count,
            "returned_count": len(candles),
            "completed_bars_only": True,
            "read_only": True,
            "execution_authorized": False,
            "broker_order_sent": False,
            "candles": candles,
        }

    def build_research_snapshot(self, logical_symbol: str, *, count: int = 500) -> dict:
        """Build H4/H1/M15 feature snapshots from synchronized completed MT5 bars."""
        bundles = {
            timeframe: self.fetch_completed_candles(logical_symbol, timeframe, count)
            for timeframe in ("M15", "H1", "H4")
        }
        snapshots = build_mtf_snapshots(
            bundles["M15"]["candles"], bundles["H1"]["candles"], bundles["H4"]["candles"]
        )
        return {
            "broker": "Exness", "platform": "MT5", "account_mode": "demo",
            "symbol": logical_symbol.upper(),
            "timeframes": {tf: data["returned_count"] for tf, data in bundles.items()},
            "snapshot_count": len(snapshots),
            "snapshots": snapshots[-100:],
            "read_only": True, "execution_authorized": False,
            "broker_order_sent": False, "live_execution_enabled": False,
        }
