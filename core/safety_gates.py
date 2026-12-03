"""Deterministic eligibility checks for a future autonomous execution release.

This module never enables or submits live orders. It evaluates evidence and returns
whether the system may proceed to a separate human-reviewed release decision.
"""
from __future__ import annotations

from math import isfinite
from typing import Any


def evaluate_safety_gates(evidence: dict[str, Any]) -> dict[str, Any]:
    """Evaluate conservative release criteria; missing or malformed evidence fails closed."""
    checks: dict[str, bool] = {}
    def number(name: str, minimum: float | None = None, maximum: float | None = None) -> bool:
        value = evidence.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            return False
        if minimum is not None and value < minimum:
            return False
        if maximum is not None and value > maximum:
            return False
        return True

    checks["kill_switch_clear"] = evidence.get("kill_switch_active") is False
    checks["market_feed_fresh"] = evidence.get("market_feed_fresh") is True
    checks["independent_model_consensus"] = number("independent_model_count", minimum=2) and evidence.get("model_consensus") is True
    checks["risk_per_trade_within_limit"] = number("risk_fraction", maximum=0.01) and evidence.get("risk_fraction", 0) > 0
    checks["daily_drawdown_within_limit"] = number("daily_drawdown", minimum=0, maximum=0.03)
    checks["weekly_drawdown_within_limit"] = number("weekly_drawdown", minimum=0, maximum=0.05)
    checks["forward_test_duration"] = number("forward_test_days", minimum=90)
    checks["forward_test_sample"] = number("forward_test_trades", minimum=300)
    checks["positive_net_expectancy"] = number("net_expectancy_r", minimum=0.10)
    checks["profit_factor_threshold"] = number("profit_factor", minimum=1.20)
    checks["maximum_forward_drawdown"] = number("forward_max_drawdown", minimum=0, maximum=0.03)
    checks["broker_reconciliation"] = number("reconciliation_rate", minimum=0.999, maximum=1)
    checks["stress_tests_passed"] = evidence.get("stress_tests_passed") is True
    checks["independent_review"] = evidence.get("independent_review_passed") is True
    checks["one_time_operator_release"] = evidence.get("operator_release_approved") is True
    passed = [name for name, ok in checks.items() if ok]
    failed = [name for name, ok in checks.items() if not ok]
    return {
        "eligible_for_live_release_review": not failed,
        "checks_passed": passed,
        "checks_failed": failed,
        "live_execution_enabled": False,
        "orders_submitted": 0,
        "note": "Passing these checks only qualifies the system for a separate release review; it does not enable live trading.",
    }