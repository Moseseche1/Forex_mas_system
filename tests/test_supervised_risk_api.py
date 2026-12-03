from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient
from config.settings import settings
from services import audit_store
import main

def test_emergency_kill_switch_requires_authenticated_reset(tmp_path,monkeypatch):
    monkeypatch.setattr(settings,"KILL_SWITCH_TOKEN","k"*40)
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    main.runtime.kill_switch_active=False
    main.supervisor.resume("test_setup")
    with TestClient(main.app) as client:
        headers={"X-Admin-Token":"k"*40}
        killed=client.post("/kill",headers=headers)
        assert killed.status_code==200 and main.runtime.kill_switch_active is True
        assert client.post("/start").status_code==423
        assert client.post("/kill/reset",headers=headers).status_code==200
        assert main.runtime.kill_switch_active is False

def test_supervised_cycle_passes_measured_quote_and_required_portfolio_evidence(monkeypatch):
    now=datetime.now(timezone.utc)
    async def candles(symbol,granularity,count):
        return [{"timestamp":(now-timedelta(minutes=5*(39-i))-timedelta(minutes=2)).isoformat(),
            "open":1.1,"high":1.101,"low":1.099,"close":1.1+i*.00001} for i in range(40)]
    async def quote(symbol):
        return {"spread":.0002,"is_fresh":True,"read_only":True}
    captured={}
    async def cycle(snapshot,**kwargs):
        captured.update(snapshot=snapshot,kwargs=kwargs)
        return {"status":"captured","decision":"no_trade","live_orders_sent":False}
    monkeypatch.setattr(main.market_data_service,"get_historical_data",candles)
    monkeypatch.setattr(main.market_data_service,"get_real_time_data",quote)
    monkeypatch.setattr(main.supervisor,"run_cycle",cycle)
    main.runtime.kill_switch_active=False
    payload={"symbol":"EURUSD","granularity":"M5","count":40,"risk_fraction":.01,
        "current_drawdown":.01,"daily_drawdown":.01,"weekly_drawdown":.02,"open_risk_fraction":.01}
    with TestClient(main.app) as client:
        response=client.post("/orchestration/cycle",json=payload)
    assert response.status_code==200
    evidence=captured["kwargs"]["risk_evidence"]
    assert evidence["spread_pips"]==2.0
    assert evidence["daily_drawdown"]==.01 and evidence["weekly_drawdown"]==.02
    assert evidence["open_risk_fraction"]==.01
    assert evidence["portfolio_evidence_verified"] is False
    assert evidence["portfolio_evidence_source"]=="not_connected"
    assert captured["snapshot"]["market_data_fresh"] is True
