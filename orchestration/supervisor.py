"""Event-driven supervised research orchestration; deliberately has no execution adapter."""
from __future__ import annotations
import asyncio, uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable
from agents.engine import analyze_market
from integrations.model_router import route_analysis
from services.audit_store import append_event, remember
from core.risk_controls import evaluate_risk_controls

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
                        market_risk_diagnostics: dict[str,Any]|None=None,
                        model_router: Callable[[dict],Awaitable[dict]]=route_analysis) -> dict:
        trace_id=str(uuid.uuid4())
        if self.paused:
            append_event("cycle.rejected",{"reason":"supervisor_paused"},trace_id)
            return {"status":"paused","decision":"no_trade","trace_id":trace_id,"live_orders_sent":False}
        async with self._semaphore:
            if self.paused:
                append_event("cycle.rejected",{"reason":"supervisor_paused_before_cycle"},trace_id)
                return {"status":"paused","decision":"no_trade","trace_id":trace_id,"live_orders_sent":False}
            quality = snapshot.get("market_data_quality")
            rejection_reason = None
            if snapshot.get("market_data_fresh") is not True:
                rejection_reason = "market_data_stale_or_unverified"
            elif snapshot.get("quote_fresh") is False:
                rejection_reason = "quote_stale_or_unverified"
            elif isinstance(quality, dict) and quality.get("fresh") is not True:
                rejection_reason = "candle_freshness_gate_failed"
            elif snapshot.get("history_fresh") is False:
                rejection_reason = "historical_market_data_stale"
            if rejection_reason:
                append_event("cycle.rejected",{"reason":rejection_reason,
                    "quote_status":snapshot.get("quote_status"),
                    "quote_age_seconds":snapshot.get("quote_age_seconds"),
                    "market_data_quality":quality},trace_id)
                return {"status":"rejected","decision":"no_trade","reason":rejection_reason,
                    "trace_id":trace_id,"mode":"research_only","live_execution_enabled":False,
                    "live_orders_sent":False}
            multi_timeframe = snapshot.get("multi_timeframe_research")
            if multi_timeframe is not None and (
                not isinstance(multi_timeframe, dict)
                or multi_timeframe.get("status") != "complete"
                or multi_timeframe.get("agreement") is not True
            ):
                append_event("cycle.rejected", {"reason": "multi_timeframe_research_incomplete_or_disagreeing"}, trace_id)
                return {"status": "blocked", "decision": "no_trade",
                    "reason": "multi_timeframe_research_incomplete_or_disagreeing",
                    "trace_id": trace_id, "mode": "research_only",
                    "live_execution_enabled": False, "orders_submitted": 0}
            market_risk = snapshot.get("market_risk_diagnostics")
            if isinstance(market_risk, dict) and market_risk.get("status") != "complete_diagnostic_only":
                reasons = market_risk.get("blocking_reasons") or ["portfolio_market_risk_diagnostics_incomplete"]
                append_event("cycle.rejected",{"reason":"portfolio_market_risk_incomplete",
                    "blocking_reasons":reasons},trace_id)
                return {"status":"blocked","decision":"no_trade",
                    "reason":"portfolio_market_risk_incomplete","blocking_reasons":reasons,
                    "trace_id":trace_id,"mode":"research_only","live_execution_enabled":False,
                    "live_orders_sent":False}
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
                    "risk_evaluation":risk_result,"trace_id":trace_id,"mode":"research_only",
                    "live_execution_enabled":False,"live_orders_sent":False,
                    "orders_submitted":0}
            market_review = None
            if market_risk_diagnostics is not None:
                components = market_risk_diagnostics.get("components") if isinstance(market_risk_diagnostics, dict) else None
                required = ("native_currency_exposure", "gross_currency_concentration",
                            "statistical_correlation", "historical_stress")
                missing = [name for name in required if not isinstance(components, dict) or components.get(name) is not True]
                complete = (isinstance(market_risk_diagnostics, dict)
                            and market_risk_diagnostics.get("status") == "complete_diagnostic_only"
                            and not missing)
                market_review = {
                    "status": "complete_diagnostic_only" if complete else "hold_for_review",
                    "missing_or_incomplete_components": missing,
                    "review_required": True,
                    "note": "Diagnostics are advisory. Completion is not trade approval; no universal correlation or stress threshold is inferred.",
                    "approval_ready": False,
                    "live_execution_enabled": False,
                    "orders_submitted": 0,
                }
                if not complete:
                    append_event("market_risk.review_required", market_review, trace_id)
                    return {"status":"hold_for_review","decision":"no_trade",
                        "reason":"portfolio_market_risk_diagnostics_incomplete",
                        "risk_evaluation":risk_result,"market_risk_review":market_review,
                        "trace_id":trace_id,"mode":"research_only",
                        "live_execution_enabled":False,"live_orders_sent":False,
                        "orders_submitted":0}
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
                if market_risk_diagnostics is not None:
                    bounded["portfolio_market_risk_diagnostics"] = market_risk_diagnostics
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
                    "risk_evaluation":risk_result,"market_risk_review":market_review,
                    "portfolio_market_risk_diagnostics":market_risk_diagnostics,
                    "mode":"research_only","orders_submitted":0,"live_execution_enabled":False,"live_orders_sent":False}
                append_event("cycle.completed",{"decision":final,"model_status":models.get("status"),
                    "live_orders_sent":False},trace_id)
                remember("research_cycle",str(snapshot.get("symbol","unknown")),{
                    "decision":final,"deterministic_decision":deterministic["decision"],
                    "model_status":models.get("status"),"risk_fraction":risk_fraction,
                    "current_drawdown":current_drawdown,"risk_evaluation":risk_result},trace_id)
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
