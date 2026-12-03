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
    defaults={"initial_equity":1000.0,"risk_fraction":.01,"stop_distance":.002,"reward_risk":2.0,
        "tick_size":.0001,"tick_value_per_lot":10.0,"volume_min":.01,"volume_max":100.0,
        "volume_step":.01,"spread":.0001,"slippage":.00002,"commission_per_lot":7.0}
    simulation_config={**defaults,**backtest_options}
    simulation_fingerprint=hashlib.sha256(json.dumps({"engine":"ema_crossover_12_26_replay_v1",
        "dataset_sha256":fingerprint,"simulation_config":simulation_config},sort_keys=True,
        separators=(",",":"),allow_nan=False).encode()).hexdigest()
    simulation=run_backtest(normalized,signals,**simulation_config)
    return {"engine":"ema_crossover_12_26_replay_v1","dataset_sha256":fingerprint,
        "simulation_sha256":simulation_fingerprint,"simulation_config":simulation_config,
        "bar_count":len(normalized),"start_time":normalized[0]["timestamp"],"end_time":normalized[-1]["timestamp"],
        "signal_timing":"signal at bar close; entry at next bar open",
        "intrabar_conflict":"stop takes precedence","mode":"historical_simulation_only",
        "live_execution_enabled":False,"orders_submitted":0,"results":simulation}
