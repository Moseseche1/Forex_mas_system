from datetime import datetime, timezone
import pytest

from core.market_intelligence import (
    MarketDataValidationError, build_mtf_snapshots, validate_candles, ema,
)


def candle(ts, price):
    return {"timestamp": ts, "open": price, "high": price + .001,
            "low": price - .001, "close": price}


def test_validate_requires_timezone_and_strict_order():
    with pytest.raises(MarketDataValidationError):
        validate_candles([candle("2026-01-01T00:00:00", 1.1)], "M15")
    with pytest.raises(MarketDataValidationError):
        validate_candles([
            candle("2026-01-01T00:00:00Z", 1.1),
            candle("2026-01-01T00:00:00Z", 1.2),
        ], "M15")


def test_ema_is_seeded_and_returns_none_before_warmup():
    assert ema([1, 2, 3, 4], 3) == [None, None, 2.0, 3.0]


def test_mtf_join_uses_only_fully_closed_higher_timeframe_bars():
    m15 = [candle("2026-01-01T04:00:00Z", 1.1),
           candle("2026-01-01T04:15:00Z", 1.101)]
    h1 = [candle(f"2026-01-01T{hour:02d}:00:00Z", 1.1 + hour*.001)
          for hour in range(4)]
    h4 = [candle("2026-01-01T00:00:00Z", 1.1)]
    snapshots = build_mtf_snapshots(m15, h1, h4, ema_period=2, atr_period=2)
    assert len(snapshots) == 2
    # At 04:15 decision time the 04:00 H1 candle is not yet closed.
    assert snapshots[1]["h1"]["candle_open"] == "2026-01-01T03:00:00+00:00"
    assert snapshots[1]["h4"]["candle_open"] == "2026-01-01T00:00:00+00:00"
    assert all(x["lookahead_safe"] for x in snapshots)
    assert all(x["broker_order_sent"] is False for x in snapshots)


def test_missing_closed_higher_timeframe_history_returns_no_snapshot():
    m15 = [candle("2026-01-01T00:00:00Z", 1.1)]
    assert build_mtf_snapshots(m15, [], [], ema_period=2, atr_period=2) == []
