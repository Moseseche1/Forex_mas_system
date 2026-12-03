"""Event-driven supervised research orchestration; deliberately has no execution adapter."""
from __future__ import annotations
import asyncio, uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable
from agents.engine import analyze_market
from integrations.model_router import route_analysis
from services.audit_store import append_event, remember

class OlympusSupervisor:
    def __init__(self, *, max_concurrent_cycles: int=1):
        self._semaphore=asyncio.Semaphore(max(1,max_concurrent_cycles))
        self.paused=False
        self.cycles_completed=0

    async def run_cycle(self, snapshot: dict[str,Any], *, closes: list[float],
                        risk_fraction: float=.01, current_drawdown: float=0.0,
                        max_bar_volatility: float=.01,
                        model_router: Callable[[dict],Awaitable[dict]]=route_analysis) -> dict:
        trace_id=str(uuid.uuid4())
        if self.paused:
            append_event("cycle.rejected",{"reason":"supervisor_paused"},trace_id)
            return {"status":"paused","decision":"no_trade","trace_id":trace_id,"live_orders_sent":False}
        async with self._semaphore:
            if self.paused:
                append_event("cycle.rejected",{"reason":"supervisor_paused_before_cycle"},trace_id)
                return {"status":"paused","decision":"no_trade","trace_id":trace_id,"live_orders_sent":False}
            if snapshot.get("market_data_fresh") is not True:
                append_event("cycle.rejected",{"reason":"market_data_stale_or_unverified"},trace_id)
                return {"status":"rejected","decision":"no_trade","reason":"market_data_stale_or_unverified",
                    "trace_id":trace_id,"mode":"research_only","live_orders_sent":False}
            started=datetime.now(timezone.utc).isoformat()
            append_event("cycle.started",{"started_at":started,"symbol":snapshot.get("symbol"),
                "timeframe":snapshot.get("timeframe"),"mode":"research_only"},trace_id)
            try:
                deterministic=analyze_market(closes,risk_fraction=risk_fraction,
                    current_drawdown=current_drawdown,max_bar_volatility=max_bar_volatility)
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
                    "mode":"research_only","live_execution_enabled":False,"live_orders_sent":False}
                append_event("cycle.completed",{"decision":final,"model_status":models.get("status"),
                    "live_orders_sent":False},trace_id)
                remember("research_cycle",str(snapshot.get("symbol","unknown")),{
                    "decision":final,"deterministic_decision":deterministic["decision"],
                    "model_status":models.get("status"),"risk_fraction":risk_fraction,
                    "current_drawdown":current_drawdown},trace_id)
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
