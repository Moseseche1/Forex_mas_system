"""Machine-readable agent capabilities and evidence requirements."""
ACTIVE=[
 {"id":"executive","status":"active","mode":"on_demand","inputs":["specialist_outputs"],"authority":"summarize_only"},
 {"id":"market_intelligence","status":"active","mode":"deterministic","inputs":["completed_ohlc"],"authority":"research_only"},
 {"id":"quantitative_research","status":"active","mode":"deterministic","inputs":["completed_ohlc"],"authority":"research_only"},
 {"id":"market_regime","status":"active","mode":"deterministic","inputs":["completed_ohlc"],"authority":"research_only"},
 {"id":"volatility","status":"active","mode":"deterministic","inputs":["completed_ohlc"],"authority":"veto_only"},
 {"id":"risk","status":"active","mode":"deterministic","inputs":["risk_evidence"],"authority":"veto_only"},
 {"id":"portfolio","status":"active","mode":"deterministic","inputs":["specialist_outputs","risk_evidence"],"authority":"consensus_only"},
]
PLANNED=[
 {"id":"macro_economics","status":"planned","requires":["verified_economic_calendar","timestamped_macro_releases"],"authority":"context_only"},
 {"id":"sentiment","status":"planned","requires":["licensed_sentiment_feed","source_attribution"],"authority":"context_only"},
 {"id":"liquidity_microstructure","status":"planned","requires":["broker_depth_or_tick_data","spread_history"],"authority":"veto_only"},
]
def get_agent_registry() -> dict:
    return {"active_agents":ACTIVE,"planned_agents":PLANNED,"active_count":len(ACTIVE),
        "planned_count":len(PLANNED),"execution_agents":0,"live_execution_enabled":False,
        "note":"Planned agents remain inactive until their required evidence feeds are connected and validated."}
