import asyncio
from orchestration.supervisor import OlympusSupervisor

def test_supervisor_fails_closed_on_model_disagreement(tmp_path,monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    async def model_router(_):
        return {"decision":"short","status":"research_consensus"}
    closes=[1.1000+i*0.0001 for i in range(40)]
    supervisor=OlympusSupervisor()
    result=asyncio.run(supervisor.run_cycle({"symbol":"EURUSD","market_data_fresh":True},closes=closes,
        model_router=model_router,max_bar_volatility=1))
    assert result["decision"]=="no_trade"
    assert result["live_orders_sent"] is False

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
