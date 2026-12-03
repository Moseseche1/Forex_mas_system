"""Independent fail-closed risk checks. This module never authorizes execution."""
from __future__ import annotations
from math import isfinite
from typing import Any

def evaluate_risk_controls(evidence: dict[str, Any], *, max_daily_drawdown: float=.03,
    max_weekly_drawdown: float=.05, max_open_risk: float=.03, max_spread_pips: float=3.0) -> dict:
    """Return research eligibility; missing or malformed evidence fails closed."""
    checks={}
    def finite_number(key):
        value=evidence.get(key)
        return isinstance(value,(int,float)) and not isinstance(value,bool) and isfinite(value)
    checks["risk_per_trade"] = finite_number("risk_fraction") and 0 < evidence["risk_fraction"] <= .01
    checks["daily_drawdown"] = finite_number("daily_drawdown") and 0 <= evidence["daily_drawdown"] <= max_daily_drawdown
    checks["weekly_drawdown"] = finite_number("weekly_drawdown") and 0 <= evidence["weekly_drawdown"] <= max_weekly_drawdown
    checks["open_portfolio_risk"] = finite_number("open_risk_fraction") and 0 <= evidence["open_risk_fraction"] <= max_open_risk
    checks["spread_limit"] = finite_number("spread_pips") and 0 <= evidence["spread_pips"] <= max_spread_pips
    checks["market_feed_fresh"] = evidence.get("market_feed_fresh") is True
    checks["portfolio_evidence_verified"] = evidence.get("portfolio_evidence_verified") is True
    checks["kill_switch_clear"] = evidence.get("kill_switch_active") is False
    failed=[name for name,passed in checks.items() if not passed]
    return {"status":"eligible_for_research_review" if not failed else "blocked",
        "checks":checks,"checks_failed":failed,"research_only":True,
        "live_execution_enabled":False,"orders_submitted":0}
