"""Fail-closed coordinator for the existing deterministic research ensemble."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from math import isfinite
import json
from typing import Any
from uuid import uuid4

from agents.engine import analyze_market
from orchestration.audit import AuditStore

MAX_MARKET_DATA_AGE_SECONDS = 300
MAX_FUTURE_SKEW_SECONDS = 30
MAX_RISK_FRACTION = 0.01


def orchestrate_market(
    closes: list[float],
    *,
    data_as_of: datetime,
    risk_fraction: float = 0.01,
    current_drawdown: float = 0.0,
    max_bar_volatility: float = 0.01,
    max_drawdown: float = 0.03,
    audit_store: AuditStore | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Coordinate analysis, apply independent vetoes, and persist an audit event.

    This function never submits, queues, or simulates a broker order.
    """
    now = now or datetime.now(timezone.utc)
    if data_as_of.tzinfo is None or data_as_of.utcoffset() is None:
        raise ValueError("data_as_of must include a timezone")
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must include a timezone")

    trace_id = str(uuid4())
    created_at = now.astimezone(timezone.utc).isoformat()
    data_time = data_as_of.astimezone(timezone.utc)
    data_time_text = data_time.isoformat()
    # String encoding keeps even rejected non-finite inputs auditable without
    # emitting non-standard JSON NaN/Infinity tokens.
    input_hash = sha256(
        json.dumps([str(value) for value in closes], separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    reasons: list[str] = []
    valid_risk = isfinite(risk_fraction) and 0 < risk_fraction <= MAX_RISK_FRACTION
    valid_drawdown = isfinite(current_drawdown) and 0 <= current_drawdown < max_drawdown
    valid_max_drawdown = isfinite(max_drawdown) and 0 < max_drawdown < 1
    valid_volatility_limit = isfinite(max_bar_volatility) and max_bar_volatility > 0
    valid_prices = all(isfinite(float(value)) and float(value) > 0 for value in closes)
    risk_veto = not valid_risk or not valid_drawdown or not valid_max_drawdown
    volatility_veto = not valid_volatility_limit
    if not valid_prices:
        reasons.append("invalid_price_data")
    if not valid_volatility_limit:
        reasons.append("invalid_volatility_threshold")
    if not valid_max_drawdown:
        reasons.append("invalid_max_drawdown")
    analysis = None

    age_seconds = (now.astimezone(timezone.utc) - data_time).total_seconds()
    if age_seconds > MAX_MARKET_DATA_AGE_SECONDS:
        reasons.append("market_data_stale")
    elif age_seconds < -MAX_FUTURE_SKEW_SECONDS:
        reasons.append("market_data_timestamp_in_future")

    if not valid_risk:
        reasons.append("risk_fraction_out_of_bounds")
    if not valid_drawdown:
        reasons.append("drawdown_limit_breached")

    if not reasons:
        try:
            analysis = analyze_market(
                closes,
                risk_fraction=risk_fraction,
                current_drawdown=current_drawdown,
                max_bar_volatility=max_bar_volatility,
            )
            volatility_veto = bool(analysis["agents"]["volatility"]["trade_veto"])
            if volatility_veto:
                reasons.append("volatility_veto")
            if analysis["agents"]["risk"]["trade_veto"]:
                risk_veto = True
                reasons.append("specialist_risk_veto")
            if analysis["decision"] == "no_trade":
                reasons.append("no_directional_consensus")
        except (ValueError, TypeError, KeyError, OverflowError):
            reasons.append("analysis_failed_closed")

    decision = "no_trade"
    if analysis is not None and not reasons and analysis["decision"] in ("long", "short"):
        decision = analysis["decision"]
    reason = ";".join(dict.fromkeys(reasons)) if reasons else "consensus_approved_for_research"

    event = {
        "trace_id": trace_id,
        "created_at": created_at,
        "data_as_of": data_time_text,
        "input_sha256": input_hash,
        "decision": decision,
        "reason": reason,
        "risk_veto": risk_veto,
        "volatility_veto": volatility_veto,
    }
    try:
        store = audit_store if audit_store is not None else AuditStore()
        store.record(event)
        audit_status = "persisted"
    except Exception:
        # A decision without a durable audit record is never allowed through.
        decision = "no_trade"
        reason = "audit_persistence_failed"
        audit_status = "failed"

    return {
        "trace_id": trace_id,
        "decision": decision,
        "reason": reason,
        "risk_gate": {
            "approved": not risk_veto,
            "risk_fraction": risk_fraction,
            "current_drawdown": current_drawdown,
            "max_drawdown": max_drawdown,
            "veto": risk_veto,
        },
        "volatility_gate": {"veto": volatility_veto},
        "analysis": analysis,
        "audit": {"status": audit_status, "input_sha256": input_hash},
        "execution": {
            "mode": "research_only",
            "orders_submitted": False,
            "live_trading_enabled": False,
        },
    }
