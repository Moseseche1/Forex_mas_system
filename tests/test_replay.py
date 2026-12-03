from datetime import datetime, timedelta, timezone
import pytest
from core.replay import run_historical_replay

def bars():
    start=datetime(2025,1,1,tzinfo=timezone.utc); result=[]; price=1.1
    for i in range(40):
        price*=1.0002 if i<20 else .9999
        result.append({"timestamp":start+timedelta(minutes=5*i),"open":price,
            "high":price+.0003,"low":price-.0003,"close":price})
    return result

def test_replay_is_deterministic_and_simulation_only():
    first=run_historical_replay(bars()); second=run_historical_replay(bars())
    assert first["dataset_sha256"]==second["dataset_sha256"]
    assert first["simulation_sha256"]==second["simulation_sha256"]
    changed=run_historical_replay(bars(),slippage=.00005)
    assert changed["dataset_sha256"]==first["dataset_sha256"]
    assert changed["simulation_sha256"]!=first["simulation_sha256"]
    assert first["bar_count"]==40
    assert first["signal_timing"]=="signal at bar close; entry at next bar open"
    assert first["live_execution_enabled"] is False and first["orders_submitted"]==0

def test_replay_rejects_non_monotonic_timestamps():
    data=bars(); data[5]["timestamp"]=data[4]["timestamp"]
    with pytest.raises(ValueError,match="strictly increasing"): run_historical_replay(data)

def test_replay_rejects_naive_timestamps():
    data=bars(); data[0]["timestamp"]=datetime(2025,1,1)
    with pytest.raises(ValueError,match="timezone"): run_historical_replay(data)
