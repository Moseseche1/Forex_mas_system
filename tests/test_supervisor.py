import asyncio
from orchestration.supervisor import OlympusSupervisor

def safe_risk_evidence(**overrides):
    data={"daily_drawdown":.01,"weekly_drawdown":.02,"open_risk_fraction":.01,"spread_pips":1.0,"kill_switch_active":False,"portfolio_evidence_verified":True}
    data.update(overrides)
    return data

def test_supervisor_fails_closed_on_model_disagreement(tmp_path,monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    calls=[]
    async def model_router(_):
        calls.append(True)
        return {"decision":"short","status":"research_consensus"}
    closes=[1.1000+i*0.0001 for i in range(40)]
    supervisor=OlympusSupervisor()
    result=asyncio.run(supervisor.run_cycle({"symbol":"EURUSD","market_data_fresh":True},closes=closes,
        model_router=model_router,max_bar_volatility=1,risk_evidence=safe_risk_evidence()))
    assert result["decision"]=="no_trade"
    assert result["live_orders_sent"] is False
    assert result["risk_evaluation"]["status"]=="eligible_for_research_review"
    assert calls==[True]

def test_paused_supervisor_refuses_cycle(tmp_path,monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    supervisor=OlympusSupervisor(); supervisor.pause()
    result=asyncio.run(supervisor.run_cycle({"symbol":"EURUSD"},closes=[1.1]*40))
    assert result["status"]=="paused"
    assert result["decision"]=="no_trade"

def test_supervisor_rejects_stale_market_data(tmp_path,monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    supervisor=OlympusSupervisor()
    result=asyncio.run(supervisor.run_cycle({"symbol":"EURUSD","market_data_fresh":False},closes=[1.1]*40))
    assert result["decision"]=="no_trade"
    assert result["reason"]=="market_data_stale_or_unverified"

def test_supervisor_blocks_model_calls_when_risk_evidence_is_missing(tmp_path,monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    called=[]
    async def model_router(_):
        called.append(True)
        return {"decision":"long","status":"research_consensus"}
    supervisor=OlympusSupervisor()
    result=asyncio.run(supervisor.run_cycle({"symbol":"EURUSD","market_data_fresh":True},
        closes=[1.1+i*.0001 for i in range(40)],model_router=model_router,max_bar_volatility=1))
    assert result["status"]=="blocked" and result["decision"]=="no_trade"
    assert "daily_drawdown" in result["risk_evaluation"]["checks_failed"]
    assert called==[]

def test_supervisor_blocks_cycle_when_portfolio_limits_are_breached(tmp_path,monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    supervisor=OlympusSupervisor()
    result=asyncio.run(supervisor.run_cycle({"symbol":"EURUSD","market_data_fresh":True},
        closes=[1.1+i*.0001 for i in range(40)],risk_evidence=safe_risk_evidence(daily_drawdown=.04),
        max_bar_volatility=1))
    assert result["status"]=="blocked"
    assert "daily_drawdown" in result["risk_evaluation"]["checks_failed"]
