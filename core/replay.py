"""Deterministic historical replay with explicit chronology and dataset fingerprinting."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from typing import Any
from core.backtest import run_backtest
from core.signals import ema_crossover

def run_historical_replay(bars: list[dict[str,Any]], **backtest_options) -> dict:
    if len(bars)<30:
        raise ValueError("At least 30 timestamped bars are required for EMA replay")
    normalized=[]
    previous=None
    for index,bar in enumerate(bars):
        timestamp=bar.get("timestamp")
        if isinstance(timestamp,datetime):
            parsed=timestamp
        elif isinstance(timestamp,str):
            try: parsed=datetime.fromisoformat(timestamp.replace("Z","+00:00"))
            except ValueError as exc: raise ValueError(f"Invalid timestamp at bar {index}") from exc
        else:
            raise ValueError(f"Missing timestamp at bar {index}")
        if parsed.tzinfo is None:
            raise ValueError("Replay timestamps must include a timezone")
        parsed=parsed.astimezone(timezone.utc)
        if previous is not None and parsed<=previous:
            raise ValueError("Replay timestamps must be strictly increasing")
        previous=parsed
        normalized.append({"timestamp":parsed.isoformat(),**{k:float(bar[k]) for k in ("open","high","low","close")}})
    closes=[bar["close"] for bar in normalized]
    signals=ema_crossover(closes,12,26)
    fingerprint=hashlib.sha256(json.dumps(normalized,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    simulation=run_backtest(normalized,signals,**backtest_options)
    return {"engine":"ema_crossover_12_26_replay_v1","dataset_sha256":fingerprint,
        "bar_count":len(normalized),"start_time":normalized[0]["timestamp"],"end_time":normalized[-1]["timestamp"],
        "signal_timing":"signal at bar close; entry at next bar open",
        "intrabar_conflict":"stop takes precedence","mode":"historical_simulation_only",
        "live_execution_enabled":False,"orders_submitted":0,"results":simulation}
