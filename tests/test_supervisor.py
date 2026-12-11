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


def complete_market_risk():
    return {
        "status": "complete_diagnostic_only",
        "components": {
            "native_currency_exposure": True,
            "gross_currency_concentration": True,
            "statistical_correlation": True,
            "historical_stress": True,
        },
    }


def test_incomplete_market_risk_holds_before_model_call(tmp_path, monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store, "DB_PATH", str(tmp_path / "audit.sqlite"))
    called = []
    async def model_router(_):
        called.append(True)
        return {"decision": "long", "status": "research_consensus"}
    diagnostics = complete_market_risk()
    diagnostics["components"]["historical_stress"] = False
    result = asyncio.run(OlympusSupervisor().run_cycle(
        {"symbol": "EURUSD", "market_data_fresh": True},
        closes=[1.1 + i * .0001 for i in range(40)],
        risk_evidence=safe_risk_evidence(), max_bar_volatility=1,
        market_risk_diagnostics=diagnostics, model_router=model_router,
    ))
    assert result["status"] == "hold_for_review"
    assert result["decision"] == "no_trade"
    assert result["market_risk_review"]["missing_or_incomplete_components"] == ["historical_stress"]
    assert called == []
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0


def test_complete_market_risk_still_requires_existing_gates_and_consensus(tmp_path, monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store, "DB_PATH", str(tmp_path / "audit.sqlite"))
    calls = []
    async def model_router(_):
        calls.append(True)
        return {"decision": "short", "status": "research_consensus"}
    result = asyncio.run(OlympusSupervisor().run_cycle(
        {"symbol": "EURUSD", "market_data_fresh": True},
        closes=[1.1 + i * .0001 for i in range(40)],
        risk_evidence=safe_risk_evidence(), max_bar_volatility=1,
        market_risk_diagnostics=complete_market_risk(), model_router=model_router,
    ))
    assert result["decision"] == "no_trade"
    assert result["market_risk_review"]["status"] == "complete_diagnostic_only"
    assert result["market_risk_review"]["review_required"] is True
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0
    assert calls == [True]


def test_hard_risk_gate_overrides_complete_market_diagnostics(tmp_path, monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store, "DB_PATH", str(tmp_path / "audit.sqlite"))
    called = []
    async def model_router(_):
        called.append(True)
        return {"decision": "long", "status": "research_consensus"}
    result = asyncio.run(OlympusSupervisor().run_cycle(
        {"symbol": "EURUSD", "market_data_fresh": True},
        closes=[1.1 + i * .0001 for i in range(40)],
        risk_evidence=safe_risk_evidence(daily_drawdown=.04),
        max_bar_volatility=1, market_risk_diagnostics=complete_market_risk(),
        model_router=model_router,
    ))
    assert result["status"] == "blocked"
    assert "daily_drawdown" in result["risk_evaluation"]["checks_failed"]
    assert called == []



def test_complete_diagnostics_are_forwarded_to_model_context(tmp_path, monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store, "DB_PATH", str(tmp_path / "audit.sqlite"))
    seen = []
    diagnostics = complete_market_risk()
    diagnostics["correlation_summary"] = {"EURUSDm|GBPUSDm": 0.82}
    async def model_router(context):
        seen.append(context.get("portfolio_market_risk_diagnostics"))
        return {"decision": "short", "status": "research_consensus"}
    result = asyncio.run(OlympusSupervisor().run_cycle(
        {"symbol": "EURUSD", "market_data_fresh": True},
        closes=[1.1 + i * .0001 for i in range(40)],
        risk_evidence=safe_risk_evidence(), max_bar_volatility=1,
        market_risk_diagnostics=diagnostics, model_router=model_router,
    ))
    assert seen == [diagnostics]
    assert result["portfolio_market_risk_diagnostics"] == diagnostics


def test_malformed_market_risk_payload_fails_closed(tmp_path, monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store, "DB_PATH", str(tmp_path / "audit.sqlite"))
    result = asyncio.run(OlympusSupervisor().run_cycle(
        {"symbol": "EURUSD", "market_data_fresh": True},
        closes=[1.1 + i * .0001 for i in range(40)],
        risk_evidence=safe_risk_evidence(), max_bar_volatility=1,
        market_risk_diagnostics=["not", "an", "object"],
    ))
    assert result["status"] == "hold_for_review"
    assert result["decision"] == "no_trade"
    assert result["market_risk_review"]["status"] == "hold_for_review"

def test_supervisor_rejects_stale_quote_even_when_terminal_feed_flag_is_true(tmp_path,monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    called=[]
    async def model_router(_):
        called.append(True)
        return {"decision":"long","status":"research_consensus"}
    result=asyncio.run(OlympusSupervisor().run_cycle(
        {"symbol":"EURUSD","market_data_fresh":True,"quote_fresh":False,
         "quote_status":"stale","quote_age_seconds":93501.7},
        closes=[1.1+i*.0001 for i in range(40)],model_router=model_router,
        risk_evidence=safe_risk_evidence(),max_bar_volatility=1))
    assert result["status"]=="rejected"
    assert result["reason"]=="quote_stale_or_unverified"
    assert result["live_execution_enabled"] is False
    assert called==[]


def test_supervisor_blocks_incomplete_portfolio_market_risk_diagnostics(tmp_path,monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    called=[]
    async def model_router(_):
        called.append(True)
        return {"decision":"long","status":"research_consensus"}
    result=asyncio.run(OlympusSupervisor().run_cycle(
        {"symbol":"EURUSD","market_data_fresh":True,
         "market_risk_diagnostics":{"status":"partially_available_or_blocked",
                                    "blocking_reasons":["stale_quote"]}},
        closes=[1.1+i*.0001 for i in range(40)],model_router=model_router,
        risk_evidence=safe_risk_evidence(),max_bar_volatility=1))
    assert result["status"]=="blocked"
    assert result["reason"]=="portfolio_market_risk_incomplete"
    assert result["live_execution_enabled"] is False
    assert called==[]
