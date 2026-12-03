import asyncio

from orchestration.supervisor import OlympusSupervisor, evaluate_portfolio_market_risk


def safe_risk_evidence(**overrides):
    evidence = {
        "daily_drawdown": 0.01,
        "weekly_drawdown": 0.02,
        "open_risk_fraction": 0.01,
        "spread_pips": 1.0,
        "kill_switch_active": False,
        "portfolio_evidence_verified": True,
    }
    evidence.update(overrides)
    return evidence


def complete_market_risk():
    return {
        "market_risk_diagnostics": {
            "status": "complete_diagnostic_only",
            "components": {
                "native_currency_exposure": True,
                "gross_currency_concentration": True,
                "statistical_correlation": True,
                "historical_stress": True,
            },
            "not_a_trade_approval": True,
        },
        "statistical_correlation": {
            "pairs": [{"correlation": 0.91}, {"correlation": -0.4}],
        },
        "historical_stress": {
            "worst_historical_scenario": {"pnl_account_currency": -125.0},
            "worst_historical_loss_fraction_of_equity": 0.0125,
        },
        "approval_ready": False,
        "live_execution_enabled": False,
        "orders_submitted": 0,
    }


def test_missing_market_risk_diagnostics_hold_before_model_call(tmp_path, monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store, "DB_PATH", str(tmp_path / "audit.sqlite"))
    called = []

    async def model_router(_):
        called.append(True)
        return {"decision": "long"}

    result = asyncio.run(OlympusSupervisor().run_cycle(
        {"symbol": "EURUSD", "market_data_fresh": True},
        closes=[1.1 + index * 0.0001 for index in range(40)],
        risk_evidence=safe_risk_evidence(),
        portfolio_market_risk=None,
        model_router=model_router,
    ))
    assert result["status"] == "completed"  # legacy callers remain compatible
    assert called == [True]


def test_incomplete_market_risk_diagnostics_hold_before_model_call(tmp_path, monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store, "DB_PATH", str(tmp_path / "audit.sqlite"))
    called = []
    diagnostics = complete_market_risk()
    diagnostics["market_risk_diagnostics"]["components"]["historical_stress"] = False

    async def model_router(_):
        called.append(True)
        return {"decision": "long"}

    result = asyncio.run(OlympusSupervisor().run_cycle(
        {"symbol": "EURUSD", "market_data_fresh": True},
        closes=[1.1 + index * 0.0001 for index in range(40)],
        risk_evidence=safe_risk_evidence(),
        portfolio_market_risk=diagnostics,
        model_router=model_router,
    ))
    assert result["status"] == "hold_for_review"
    assert result["decision"] == "no_trade"
    assert result["reason"] == "portfolio_market_risk_diagnostics_incomplete"
    assert called == []
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0


def test_complete_market_risk_is_observed_but_does_not_authorize_execution(tmp_path, monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store, "DB_PATH", str(tmp_path / "audit.sqlite"))

    async def model_router(_):
        return {"decision": "long", "status": "research_consensus"}

    result = asyncio.run(OlympusSupervisor().run_cycle(
        {"symbol": "EURUSD", "market_data_fresh": True},
        closes=[1.1 + index * 0.0001 for index in range(40)],
        risk_evidence=safe_risk_evidence(),
        portfolio_market_risk=complete_market_risk(),
        max_bar_volatility=1,
        model_router=model_router,
    ))
    assert result["status"] == "completed"
    review = result["portfolio_market_risk_evaluation"]
    assert review["status"] == "diagnostics_complete_reviewable"
    assert review["observations"]["correlation_pair_count"] == 2
    assert review["observations"]["absolute_correlations"] == [0.91, 0.4]
    assert review["observations"]["worst_loss_fraction_of_equity"] == 0.0125
    assert review["approval_ready"] is False
    assert result["live_execution_enabled"] is False
    assert result["live_orders_sent"] is False
    assert result["orders_submitted"] == 0


def test_existing_kill_switch_and_portfolio_gates_override_complete_diagnostics(tmp_path, monkeypatch):
    from services import audit_store
    monkeypatch.setattr(audit_store, "DB_PATH", str(tmp_path / "audit.sqlite"))

    async def model_router(_):
        raise AssertionError("model must not be called when hard risk gates fail")

    result = asyncio.run(OlympusSupervisor().run_cycle(
        {"symbol": "EURUSD", "market_data_fresh": True},
        closes=[1.1 + index * 0.0001 for index in range(40)],
        risk_evidence=safe_risk_evidence(kill_switch_active=True),
        portfolio_market_risk=complete_market_risk(),
        model_router=model_router,
    ))
    assert result["status"] == "blocked"
    assert "kill_switch_clear" in result["risk_evaluation"]["checks_failed"]
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0


def test_market_risk_classifier_never_sets_approval_ready():
    result = evaluate_portfolio_market_risk(complete_market_risk())
    assert result["status"] == "diagnostics_complete_reviewable"
    assert result["review_required"] is True
    assert result["approval_ready"] is False
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0
