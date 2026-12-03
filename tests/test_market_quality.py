from datetime import datetime, timedelta, timezone
from core.market_quality import assess_candle_freshness

def test_freshness_accepts_recent_completed_candle():
    now=datetime(2026,12,3,12,tzinfo=timezone.utc)
    result=assess_candle_freshness([{"timestamp":(now-timedelta(minutes=4)).isoformat()}],"M5",now=now)
    assert result["fresh"] is True

def test_freshness_rejects_stale_or_future_candle():
    now=datetime(2026,12,3,12,tzinfo=timezone.utc)
    stale=assess_candle_freshness([{"timestamp":(now-timedelta(hours=1)).isoformat()}],"M5",now=now)
    future=assess_candle_freshness([{"timestamp":(now+timedelta(minutes=1)).isoformat()}],"M5",now=now)
    assert stale["fresh"] is False and future["fresh"] is False

def test_freshness_fails_closed_on_missing_timestamp():
    result=assess_candle_freshness([{}],"H1")
    assert result["fresh"] is False
