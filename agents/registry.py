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
RESEARCH_SPECIALISTS=[
 {"id":"trend_persistence","status":"active","method":"20-bar Kaufman-style efficiency ratio","authority":"research_vote"},
 {"id":"market_structure","status":"active","method":"20-bar close breakout check","authority":"contradiction_veto"},
 {"id":"realized_volatility","status":"active","method":"20-return sample standard deviation","authority":"volatility_veto"},
]
def get_agent_registry() -> dict:
    return {"active_agents":ACTIVE,"research_specialists":RESEARCH_SPECIALISTS,
        "planned_agents":PLANNED,"active_count":len(ACTIVE),"research_specialist_count":len(RESEARCH_SPECIALISTS),
        "planned_count":len(PLANNED),"execution_agents":0,"live_execution_enabled":False,
        "note":"Research specialists use only validated price history. Planned external-data agents remain inactive until their evidence feeds are connected and validated."}
