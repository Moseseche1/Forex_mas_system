from core.safety_gates import evaluate_safety_gates


def valid_evidence():
    return {
        "kill_switch_active": False, "market_feed_fresh": True,
        "independent_model_count": 3, "model_consensus": True,
        "risk_fraction": 0.01, "daily_drawdown": 0.01, "weekly_drawdown": 0.02,
        "forward_test_days": 120, "forward_test_trades": 350,
        "net_expectancy_r": 0.15, "profit_factor": 1.35,
        "forward_max_drawdown": 0.025, "reconciliation_rate": 1.0,
        "stress_tests_passed": True, "independent_review_passed": True,
        "operator_release_approved": True,
    }


def test_missing_evidence_fails_closed():
    result = evaluate_safety_gates({})
    assert result["eligible_for_live_release_review"] is False
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0


def test_all_gates_only_qualify_for_separate_review():
    result = evaluate_safety_gates(valid_evidence())
    assert result["eligible_for_live_release_review"] is True
    assert result["live_execution_enabled"] is False


def test_risk_or_drawdown_breach_blocks_release():
    evidence = valid_evidence()
    evidence["risk_fraction"] = 0.02
    evidence["daily_drawdown"] = 0.04
    result = evaluate_safety_gates(evidence)
    assert result["eligible_for_live_release_review"] is False
    assert "risk_per_trade_within_limit" in result["checks_failed"]
    assert "daily_drawdown_within_limit" in result["checks_failed"]