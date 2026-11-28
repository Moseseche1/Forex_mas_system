"""Leakage-safe multi-timeframe market intelligence primitives.

All timestamps represent candle OPEN times. A higher-timeframe candle is usable
only after its full interval has closed; this prevents look-ahead in M15 research.
This module computes descriptive features only and never emits broker orders.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Iterable

TIMEFRAME_MINUTES = {"M15": 15, "H1": 60, "H4": 240}


class MarketDataValidationError(ValueError):
    pass


def _timestamp(value: str | datetime) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise MarketDataValidationError(f"Invalid ISO timestamp: {value}") from exc
    if value.tzinfo is None:
        raise MarketDataValidationError("Candle timestamps must include a timezone")
    return value.astimezone(timezone.utc)


def validate_candles(candles: Iterable[dict], timeframe: str) -> list[dict]:
    """Validate and normalize strictly increasing completed OHLC candles."""
    if timeframe not in TIMEFRAME_MINUTES:
        raise MarketDataValidationError(f"Unsupported timeframe: {timeframe}")
    result = []
    previous = None
    for index, candle in enumerate(candles):
        try:
            stamp = _timestamp(candle["timestamp"])
            o, h, l, c = (float(candle[k]) for k in ("open", "high", "low", "close"))
        except (KeyError, TypeError, ValueError) as exc:
            raise MarketDataValidationError(f"Malformed candle at index {index}") from exc
        if not all(isfinite(x) and x > 0 for x in (o, h, l, c)):
            raise MarketDataValidationError(f"Non-positive/non-finite OHLC at index {index}")
        if h < max(o, c) or l > min(o, c) or h < l:
            raise MarketDataValidationError(f"Invalid OHLC geometry at index {index}")
        if previous is not None and stamp <= previous:
            raise MarketDataValidationError("Candle timestamps must be strictly increasing")
        previous = stamp
        result.append({"timestamp": stamp, "open": o, "high": h, "low": l, "close": c})
    return result


def ema(values: list[float], period: int) -> list[float | None]:
    if period < 1:
        raise ValueError("period must be positive")
    output: list[float | None] = [None] * len(values)
    if len(values) < period:
        return output
    seed = sum(values[:period]) / period
    output[period - 1] = seed
    alpha = 2.0 / (period + 1)
    current = seed
    for i in range(period, len(values)):
        current = alpha * values[i] + (1 - alpha) * current
        output[i] = current
    return output


def atr(candles: list[dict], period: int = 14) -> list[float | None]:
    if period < 1:
        raise ValueError("period must be positive")
    trs = []
    previous_close = None
    for candle in candles:
        high, low, close = candle["high"], candle["low"], candle["close"]
        trs.append(high - low if previous_close is None else
                   max(high - low, abs(high - previous_close), abs(low - previous_close)))
        previous_close = close
    return ema(trs, period)


def _latest_closed(candles: list[dict], timeframe: str, at: datetime):
    duration = timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    eligible = [c for c in candles if c["timestamp"] + duration <= at]
    return eligible[-1] if eligible else None


def build_mtf_snapshots(m15: Iterable[dict], h1: Iterable[dict], h4: Iterable[dict],
                        *, ema_period: int = 20, atr_period: int = 14) -> list[dict]:
    """Join each M15 decision point to the latest fully closed H1/H4 bars."""
    if ema_period < 2 or atr_period < 2:
        raise ValueError("EMA and ATR periods must be at least 2")
    m15c = validate_candles(m15, "M15")
    h1c = validate_candles(h1, "H1")
    h4c = validate_candles(h4, "H4")
    h1_ema = ema([c["close"] for c in h1c], ema_period)
    h4_ema = ema([c["close"] for c in h4c], ema_period)
    h1_atr = atr(h1c, atr_period)
    h4_atr = atr(h4c, atr_period)
    h1_idx = {c["timestamp"]: i for i, c in enumerate(h1c)}
    h4_idx = {c["timestamp"]: i for i, c in enumerate(h4c)}
    snapshots = []
    for entry in m15c:
        decision_time = entry["timestamp"] + timedelta(minutes=15)
        one = _latest_closed(h1c, "H1", decision_time)
        four = _latest_closed(h4c, "H4", decision_time)
        if one is None or four is None:
            continue
        i1, i4 = h1_idx[one["timestamp"]], h4_idx[four["timestamp"]]
        e1, e4 = h1_ema[i1], h4_ema[i4]
        a1, a4 = h1_atr[i1], h4_atr[i4]
        if None in (e1, e4, a1, a4) or e1 == 0 or e4 == 0:
            regime = "insufficient_history"
            bias = "unavailable"
        else:
            bias = "bullish" if one["close"] > e1 else "bearish" if one["close"] < e1 else "neutral"
            h4_bias = "bullish" if four["close"] > e4 else "bearish" if four["close"] < e4 else "neutral"
            regime = "trend" if bias == h4_bias and bias != "neutral" else "mixed_or_transition"
        snapshots.append({
            "decision_time": decision_time.isoformat(),
            "entry_m15": entry,
            "h1": {"candle_open": one["timestamp"].isoformat(), "close": one["close"],
                   "ema": e1, "atr": a1, "bias": bias},
            "h4": {"candle_open": four["timestamp"].isoformat(), "close": four["close"],
                   "ema": e4, "atr": a4},
            "regime": regime,
            "lookahead_safe": True,
            "execution_authorized": False,
            "broker_order_sent": False,
        })
    return snapshots
