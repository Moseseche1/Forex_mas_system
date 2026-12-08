from datetime import datetime, timedelta, timezone
import pytest
from services.market_data_reliability import analyze_candle_reliability, compare_candle_captures

NOW = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)

def bar(ts, close=1.1):
    return {"time_unix": ts, "open": close, "high": close + .001, "low": close - .001,
            "close": close, "tick_volume": 10, "spread_points": 2}

def payload(bars, captured=None):
    return {"symbol": "EURUSDm", "timeframe": "M5", "interval_seconds": 300,
            "bars": bars, "validation_errors": [], "source": "metatrader5_local_terminal",
            "captured_at": (captured or NOW).isoformat()}

def test_gap_fully_inside_explicit_closure_is_classified_not_filled():
    start = int((NOW - timedelta(hours=2)).timestamp())
    data = payload([bar(start), bar(start + 3600)])
    closure = [{"start": datetime.fromtimestamp(start + 300, timezone.utc).isoformat(),
                "end": datetime.fromtimestamp(start + 3600, timezone.utc).isoformat()}]
    result = analyze_candle_reliability(data, closed_intervals_utc=closure, now=NOW)
    assert result["status"] == "reliable_with_configured_closures"
    assert result["configured_session_closure_gap_count"] == 1
    assert result["unclassified_gap_count"] == 0
    assert result["bar_count"] == 2

def test_unclassified_gap_holds_for_review():
    start = int((NOW - timedelta(hours=2)).timestamp())
    result = analyze_candle_reliability(payload([bar(start), bar(start + 3600)]), now=NOW)
    assert result["status"] == "hold_for_review"
    assert result["unclassified_gap_count"] == 1

def test_partial_closure_overlap_is_not_misclassified_as_closed():
    start = int((NOW - timedelta(hours=2)).timestamp())
    data = payload([bar(start), bar(start + 3600)])
    closure = [{"start": datetime.fromtimestamp(start + 600, timezone.utc).isoformat(),
                "end": datetime.fromtimestamp(start + 3600, timezone.utc).isoformat()}]
    result = analyze_candle_reliability(data, closed_intervals_utc=closure, now=NOW)
    assert result["unclassified_gap_count"] == 1

def test_stale_capture_holds_for_review():
    result = analyze_candle_reliability(
        payload([bar(int(NOW.timestamp()))], captured=NOW - timedelta(hours=1)), now=NOW)
    assert result["status"] == "hold_for_review"
    assert result["capture_fresh"] is False

def test_existing_validation_errors_degrade_report():
    data = payload([bar(int((NOW - timedelta(minutes=10)).timestamp()))])
    data["validation_errors"] = ["duplicate_candle_timestamps"]
    assert analyze_candle_reliability(data, now=NOW)["status"] == "degraded"

def test_identical_captures_are_detected():
    result = compare_candle_captures(payload([bar(1000), bar(1300)]), payload([bar(1000), bar(1300)]))
    assert result["status"] == "unchanged_capture"
    assert result["overlapping_bar_count"] == 2

def test_new_bars_with_consistent_overlap_are_progress():
    result = compare_candle_captures(payload([bar(1000), bar(1300)]),
                                    payload([bar(1000), bar(1300), bar(1600)]))
    assert result["status"] == "consistent_progress"
    assert result["new_bar_count"] == 1

def test_revised_closed_bar_holds_for_review():
    result = compare_candle_captures(payload([bar(1000), bar(1300)]),
                                    payload([bar(1000), bar(1300, close=1.2)]))
    assert result["status"] == "hold_for_review"
    assert result["revised_closed_bar_timestamps"] == [1300]

def test_capture_comparison_rejects_mismatched_identity():
    first, second = payload([bar(1000)]), payload([bar(1000)])
    second["symbol"] = "EURUSD"
    with pytest.raises(ValueError):
        compare_candle_captures(first, second)
