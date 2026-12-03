from datetime import datetime, timezone
from math import exp, sin, cos
import pytest

from services.statistical_correlation import StatisticalCorrelation


NOW = datetime.now(timezone.utc)
START = 1_800_000_000
INTERVAL = 300


def payload(closes, *, offset=0, source="metatrader5_local_terminal",
            closed=True, quality="valid", errors=None, captured=None, timeframe="M5"):
    bars = [
        {"time_unix": START + offset + index * INTERVAL, "close": close}
        for index, close in enumerate(closes)
    ]
    return {
        "symbol": "EURUSDm", "timeframe": timeframe, "interval_seconds": INTERVAL,
        "bars": bars, "source": source, "closed_candles_only": closed,
        "data_quality": quality, "validation_errors": errors or [],
        "captured_at": (captured or NOW).isoformat(),
    }


def prices_from_returns(returns):
    prices = [1.0]
    for value in returns:
        prices.append(prices[-1] * exp(value))
    return prices


def run(left, right, **kwargs):
    return StatisticalCorrelation.analyze(
        {"EURUSDm": payload(left), "GBPUSDm": payload(right)},
        timeframe="M5", now=NOW, **kwargs,
    )["pairs"][0]


def test_perfectly_correlated_returns_are_one():
    returns = [0.001 * sin(index * 0.37) + 0.0002 * cos(index * 0.11) for index in range(150)]
    result = run(prices_from_returns(returns), prices_from_returns(returns))
    assert result["correlation"] == pytest.approx(1.0)
    assert result["sample_count"] == 150


def test_inverse_correlated_returns_are_minus_one():
    returns = [0.001 * sin(index * 0.37) + 0.0002 * cos(index * 0.11) for index in range(150)]
    result = run(prices_from_returns(returns), prices_from_returns([-value for value in returns]))
    assert result["correlation"] == pytest.approx(-1.0)


def test_uncorrelated_deterministic_returns_are_near_zero():
    left = [0.001 * sin(index * 0.31) for index in range(180)]
    right = [0.001 * cos(index * 0.47) for index in range(180)]
    result = run(prices_from_returns(left), prices_from_returns(right))
    assert abs(result["correlation"]) < 0.15


def test_exact_timestamp_alignment_rejects_non_overlapping_series():
    left = prices_from_returns([0.001 * sin(i) for i in range(130)])
    right = prices_from_returns([0.001 * cos(i) for i in range(130)])
    result = StatisticalCorrelation.analyze(
        {"EURUSDm": payload(left), "GBPUSDm": payload(right, offset=1)},
        timeframe="M5", min_samples=100, window=120, now=NOW,
    )
    assert result["pairs"][0]["correlation"] is None
    assert result["pairs"][0]["aligned_return_count"] == 0
    assert result["forward_fill_used"] is False


def test_missing_bar_is_not_filled_and_reduces_aligned_returns():
    returns = [0.001 * sin(index * 0.37) for index in range(150)]
    left = payload(prices_from_returns(returns))
    right = payload(prices_from_returns(returns))
    right["bars"].pop(70)
    result = StatisticalCorrelation.analyze(
        {"EURUSDm": left, "GBPUSDm": right},
        timeframe="M5", min_samples=100, window=140, now=NOW,
    )
    assert result["pairs"][0]["aligned_return_count"] < 150
    assert result["pairs"][0]["correlation"] is not None


def test_too_few_samples_blocks_instead_of_returning_zero():
    result = run([1 + i * 0.001 for i in range(30)], [1 + i * 0.002 for i in range(30)])
    assert result["correlation"] is None
    assert result["status"] == "blocked_insufficient_or_constant_returns"


def test_stale_capture_is_blocked():
    old = NOW.replace(year=NOW.year - 1)
    result = StatisticalCorrelation.analyze(
        {"EURUSDm": payload([1 + i * .001 for i in range(130)], captured=old),
         "GBPUSDm": payload([1 + i * .002 for i in range(130)])},
        timeframe="M5", now=NOW,
    )
    assert "EURUSDm" in result["blocked_symbols"]
    assert result["blocked_symbols"]["EURUSDm"] == "stale_or_future_candle_capture"


@pytest.mark.parametrize("overrides,reason", [
    ({"source": "oanda"}, "non_mt5_candle_source"),
    ({"closed": False}, "forming_or_unverified_candles"),
    ({"quality": "degraded"}, "degraded_candle_quality"),
    ({"errors": ["duplicate_candle_timestamps"]}, "candle_validation_errors"),
])
def test_untrusted_candle_source_is_blocked(overrides, reason):
    left = payload([1 + i * .001 for i in range(130)], **overrides)
    right = payload([1 + i * .002 for i in range(130)])
    result = StatisticalCorrelation.analyze(
        {"EURUSDm": left, "GBPUSDm": right}, timeframe="M5", now=NOW,
    )
    assert result["blocked_symbols"]["EURUSDm"] == reason


def test_zero_or_non_finite_close_is_blocked():
    left = payload([1 + i * .001 for i in range(130)])
    left["bars"][40]["close"] = 0
    right = payload([1 + i * .002 for i in range(130)])
    result = StatisticalCorrelation.analyze(
        {"EURUSDm": left, "GBPUSDm": right}, timeframe="M5", now=NOW,
    )
    assert result["blocked_symbols"]["EURUSDm"] == "invalid_or_non_finite_close"


def test_duplicate_and_out_of_order_bars_are_blocked():
    left = payload([1 + i * .001 for i in range(130)])
    left["bars"][50]["time_unix"] = left["bars"][49]["time_unix"]
    right = payload([1 + i * .002 for i in range(130)])
    result = StatisticalCorrelation.analyze(
        {"EURUSDm": left, "GBPUSDm": right}, timeframe="M5", now=NOW,
    )
    assert result["blocked_symbols"]["EURUSDm"] == "duplicate_candle_timestamps"


def test_constant_returns_produce_unavailable_correlation_not_nan():
    result = run([1.0] * 150, [1.0 + index * .001 for index in range(150)])
    assert result["correlation"] is None


def test_window_uses_latest_returns_and_reports_previous_window():
    returns = [0.001 * sin(index * .31) for index in range(450)]
    result = run(prices_from_returns(returns), prices_from_returns(returns), min_samples=100, window=150)
    assert result["sample_count"] == 150
    assert result["previous_window_correlation"] == pytest.approx(1.0)
    assert result["absolute_window_change"] == pytest.approx(0.0)


def test_result_never_approves_or_executes():
    left = prices_from_returns([0.001 * sin(i * .37) for i in range(130)])
    result = StatisticalCorrelation.analyze(
        {"EURUSDm": payload(left), "GBPUSDm": payload(left)},
        timeframe="M5", now=NOW,
    )
    assert result["approval_ready"] is False
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0


def test_distinct_out_of_order_bars_are_blocked():
    left = payload([1 + i * .001 for i in range(130)])
    left["bars"][50], left["bars"][51] = left["bars"][51], left["bars"][50]
    right = payload([1 + i * .002 for i in range(130)])
    result = StatisticalCorrelation.analyze(
        {"EURUSDm": left, "GBPUSDm": right}, timeframe="M5", now=NOW,
    )
    assert result["blocked_symbols"]["EURUSDm"] == "out_of_order_candles"


def test_timeframe_mismatch_is_blocked():
    left = payload([1 + i * .001 for i in range(130)], timeframe="M15")
    right = payload([1 + i * .002 for i in range(130)])
    result = StatisticalCorrelation.analyze(
        {"EURUSDm": left, "GBPUSDm": right}, timeframe="M5", now=NOW,
    )
    assert result["blocked_symbols"]["EURUSDm"] == "timeframe_mismatch"


def test_future_capture_timestamp_is_blocked():
    from datetime import timedelta
    future = NOW + timedelta(minutes=1)
    result = StatisticalCorrelation.analyze(
        {"EURUSDm": payload([1 + i * .001 for i in range(130)], captured=future),
         "GBPUSDm": payload([1 + i * .002 for i in range(130)])},
        timeframe="M5", now=NOW,
    )
    assert result["blocked_symbols"]["EURUSDm"] == "stale_or_future_candle_capture"
