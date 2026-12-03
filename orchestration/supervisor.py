"""Event-driven supervised research orchestration; deliberately has no execution adapter."""
from __future__ import annotations
import asyncio, uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable
from agents.engine import analyze_market
from integrations.model_router import route_analysis
from services.audit_store import append_event, remember
from core.risk_controls import evaluate_risk_controls


def evaluate_portfolio_market_risk(diagnostics: dict[str, Any] | None) -> dict:
    """Classify portfolio diagnostics without turning them into trade approval.

    Missing or incomplete diagnostics create a review hold. A complete bundle
    remains descriptive: correlations and historical scenarios are exposed for
    operator interpretation, with no invented universal risk thresholds.
    """
    if not isinstance(diagnostics, dict):
        return {
            "status": "hold_for_review",
            "reason": "portfolio_market_risk_diagnostics_missing",
            "components": {},
            "review_required": True,
            "approval_ready": False,
            "live_execution_enabled": False,
            "orders_submitted": 0,
        }

    bundle = diagnostics.get("market_risk_diagnostics")
    components = bundle.get("components") if isinstance(bundle, dict) else None
    required = (
        "native_currency_exposure",
        "gross_currency_concentration",
        "statistical_correlation",
        "historical_stress",
    )
    complete = (
        isinstance(bundle, dict)
        and bundle.get("status") == "complete_diagnostic_only"
        and isinstance(components, dict)
        and all(components.get(key) is True for key in required)
    )
    correlation = diagnostics.get("statistical_correlation")
    stress = diagnostics.get("historical_stress")
    pairs = correlation.get("pairs", []) if isinstance(correlation, dict) else []
    correlations = [
        row.get("correlation") for row in pairs
        if isinstance(row, dict) and isinstance(row.get("correlation"), (int, float))
        and not isinstance(row.get("correlation"), bool)
    ]
    worst = stress.get("worst_historical_scenario") if isinstance(stress, dict) else None
    worst_pnl = worst.get("pnl_account_currency") if isinstance(worst, dict) else None
    worst_loss_fraction = stress.get("worst_historical_loss_fraction_of_equity") if isinstance(stress, dict) else None
    return {
        "status": "diagnostics_complete_reviewable" if complete else "hold_for_review",
        "reason": None if complete else "portfolio_market_risk_diagnostics_incomplete",
        "components": {key: components.get(key) is True for key in required}
            if isinstance(components, dict) else {key: False for key in required},
        "observations": {
            "correlation_pair_count": len(pairs) if isinstance(pairs, list) else 0,
            "absolute_correlations": [abs(value) for value in correlations],
            "worst_historical_scenario_pnl_account_currency": worst_pnl,
            "worst_loss_fraction_of_equity": worst_loss_fraction,
        },
        "interpretation": (
            "Descriptive diagnostics only. Review correlation and historical stress in context; "
            "no universal thresholds are applied and these metrics do not authorize a trade."
        ),
        "review_required": True,
        "approval_ready": False,
        "live_execution_enabled": False,
        "orders_submitted": 0,
    }


class OlympusSupervisor:
    def __init__(self, *, max_concurrent_cycles: int=1):
        self._semaphore=asyncio.Semaphore(max(1,max_concurrent_cycles))
        self.paused=False
        self.cycles_completed=0

    async def run_cycle(self, snapshot: dict[str,Any], *, closes: list[float],
                        risk_fraction: float=.01, current_drawdown: float=0.0,
                        max_bar_volatility: float=.01,
                        risk_evidence: dict[str,Any]|None=None,
                        risk_limits: dict[str,float]|None=None,
                        portfolio_market_risk: dict[str,Any]|None=None,
                        model_router: Callable[[dict],Awaitable[dict]]=route_analysis) -> dict:
        trace_id=str(uuid.uuid4())
        if self.paused:
            append_event("cycle.rejected",{"reason":"supervisor_paused"},trace_id)
            return {"status":"paused","decision":"no_trade","trace_id":trace_id,"live_orders_sent":False,
                    "live_execution_enabled":False,"orders_submitted":0}
        async with self._semaphore:
            if self.paused:
                append_event("cycle.rejected",{"reason":"supervisor_paused_before_cycle"},trace_id)
                return {"status":"paused","decision":"no_trade","trace_id":trace_id,"live_orders_sent":False,
                        "live_execution_enabled":False,"orders_submitted":0}
            if snapshot.get("market_data_fresh") is not True:
                append_event("cycle.rejected",{"reason":"market_data_stale_or_unverified"},trace_id)
                return {"status":"rejected","decision":"no_trade","reason":"market_data_stale_or_unverified",
                    "trace_id":trace_id,"mode":"research_only","live_orders_sent":False,
                    "live_execution_enabled":False,"orders_submitted":0}

            market_risk_result = None
            if portfolio_market_risk is not None:
                market_risk_result = evaluate_portfolio_market_risk(portfolio_market_risk)
                append_event("portfolio_market_risk.reviewed",{
                    "status":market_risk_result["status"],
                    "reason":market_risk_result["reason"],
                    "components":market_risk_result["components"],
                    "live_execution_enabled":False,"orders_submitted":0},trace_id)
                if market_risk_result["status"] == "hold_for_review":
                    return {"status":"hold_for_review","decision":"no_trade",
                        "reason":market_risk_result["reason"],
                        "portfolio_market_risk_evaluation":market_risk_result,
                        "trace_id":trace_id,"mode":"research_only",
                        "live_execution_enabled":False,"live_orders_sent":False,"orders_submitted":0}

            evidence=dict(risk_evidence or {})
            evidence["risk_fraction"]=risk_fraction
            evidence["market_feed_fresh"]=snapshot.get("market_data_fresh") is True
            evidence["portfolio_evidence_verified"]=evidence.get("portfolio_evidence_verified") is True
            evidence["kill_switch_active"]=bool(evidence.get("kill_switch_active",True) or self.paused)
            risk_result=evaluate_risk_controls(evidence,**(risk_limits or {}))
            append_event("risk.gate_evaluated",{"status":risk_result["status"],
                "checks":risk_result["checks"],"checks_failed":risk_result["checks_failed"]},trace_id)
            if risk_result["status"]!="eligible_for_research_review":
                return {"status":"blocked","decision":"no_trade","reason":"risk_gate_blocked",
                    "risk_evaluation":risk_result,"portfolio_market_risk_evaluation":market_risk_result,
                    "trace_id":trace_id,"mode":"research_only",
                    "live_execution_enabled":False,"live_orders_sent":False,"orders_submitted":0}
            started=datetime.now(timezone.utc).isoformat()
            append_event("cycle.started",{"started_at":started,"symbol":snapshot.get("symbol"),
                "timeframe":snapshot.get("timeframe"),"mode":"research_only"},trace_id)
            try:
                deterministic=analyze_market(closes,risk_fraction=risk_fraction,
                    current_drawdown=max(current_drawdown,float(evidence["daily_drawdown"])),
                    max_bar_volatility=max_bar_volatility)
                append_event("specialists.completed",{"decision":deterministic["decision"],
                    "confidence":deterministic["confidence"],"agents":deterministic["agents"]},trace_id)
                bounded={**snapshot,"deterministic_research":deterministic,"trace_id":trace_id}
                models=await model_router(bounded)
                decision=models.get("decision","no_trade")
                if deterministic["decision"]=="no_trade" or decision not in {"long","short"}:
                    final="no_trade"
                elif decision!=deterministic["decision"]:
                    final="no_trade"
                else:
                    final=decision
                result={"status":"completed","trace_id":trace_id,"decision":final,
                    "deterministic_research":deterministic,"model_consensus":models,
                    "risk_evaluation":risk_result,
                    "portfolio_market_risk_evaluation":market_risk_result,
                    "mode":"research_only","live_execution_enabled":False,"live_orders_sent":False,
                    "orders_submitted":0}
                append_event("cycle.completed",{"decision":final,"model_status":models.get("status"),
                    "live_orders_sent":False,"orders_submitted":0},trace_id)
                remember("research_cycle",str(snapshot.get("symbol","unknown")),{
                    "decision":final,"deterministic_decision":deterministic["decision"],
                    "model_status":models.get("status"),"risk_fraction":risk_fraction,
                    "current_drawdown":current_drawdown,"risk_evaluation":risk_result,
                    "portfolio_market_risk_evaluation":market_risk_result},trace_id)
                self.cycles_completed+=1
                return result
            except Exception as exc:
                append_event("cycle.failed",{"error_type":type(exc).__name__},trace_id)
                raise

    def pause(self, reason: str="operator_pause") -> dict:
        self.paused=True
        event=append_event("supervisor.paused",{"reason":reason},"supervisor")
        return {"paused":True,"event_id":event["event_id"],"live_execution_enabled":False}

    def resume(self, reason: str="operator_resume") -> dict:
        self.paused=False
        event=append_event("supervisor.resumed",{"reason":reason},"supervisor")
        return {"paused":False,"event_id":event["event_id"],"live_execution_enabled":False}

supervisor=OlympusSupervisor()
