from core.risk_controls import evaluate_risk_controls

def evidence():
    return {"risk_fraction":.01,"daily_drawdown":.01,"weekly_drawdown":.02,
        "open_risk_fraction":.02,"spread_pips":1.2,"market_feed_fresh":True,"kill_switch_active":False,"portfolio_evidence_verified":True}

def test_risk_controls_pass_only_research_review():
    result=evaluate_risk_controls(evidence())
    assert result["status"]=="eligible_for_research_review"
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"]==0

def test_risk_controls_fail_closed_on_missing_or_breached_evidence():
    data=evidence(); data["spread_pips"]=8
    del data["market_feed_fresh"]
    result=evaluate_risk_controls(data)
    assert result["status"]=="blocked"
    assert "spread_limit" in result["checks_failed"]
    assert "market_feed_fresh" in result["checks_failed"]

def test_risk_controls_rejects_bool_as_numeric():
    data=evidence(); data["risk_fraction"]=True
    assert "risk_per_trade" in evaluate_risk_controls(data)["checks_failed"]

def test_risk_controls_block_unverified_portfolio_even_when_numbers_look_safe():
    data=evidence(); data["portfolio_evidence_verified"]=False
    result=evaluate_risk_controls(data)
    assert result["status"]=="blocked"
    assert result["checks_failed"]==["portfolio_evidence_verified"]
