"""Fail-closed freshness assessment for completed market candles."""
from datetime import datetime, timezone

MAX_AGE_SECONDS={"M1":180,"M5":900,"M15":2700,"M30":5400,"H1":10800,"H4":43200,"D":259200}

def assess_candle_freshness(candles:list[dict], timeframe:str, *, now:datetime|None=None)->dict:
    if timeframe not in MAX_AGE_SECONDS:
        raise ValueError("Unsupported candle timeframe")
    if not candles or not isinstance(candles[-1],dict) or not candles[-1].get("timestamp"):
        return {"fresh":False,"reason":"missing_latest_candle_timestamp","age_seconds":None,
                "max_age_seconds":MAX_AGE_SECONDS[timeframe]}
    try:
        timestamp=datetime.fromisoformat(str(candles[-1]["timestamp"]).replace("Z","+00:00"))
        if timestamp.tzinfo is None:
            raise ValueError("timezone required")
        timestamp=timestamp.astimezone(timezone.utc)
    except (TypeError,ValueError):
        return {"fresh":False,"reason":"invalid_latest_candle_timestamp","age_seconds":None,
                "max_age_seconds":MAX_AGE_SECONDS[timeframe]}
    current=now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    age=(current.astimezone(timezone.utc)-timestamp).total_seconds()
    limit=MAX_AGE_SECONDS[timeframe]
    fresh=0<=age<=limit
    return {"fresh":fresh,"reason":"fresh" if fresh else "stale_or_future_candle",
            "age_seconds":round(age,3),"max_age_seconds":limit}
