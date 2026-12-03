from agents.registry import get_agent_registry

def test_registry_separates_active_and_planned_evidence_agents():
    registry=get_agent_registry()
    assert registry["active_count"]==7 and registry["planned_count"]==3
    assert registry["execution_agents"]==0 and registry["live_execution_enabled"] is False
    assert all(agent["status"]=="planned" for agent in registry["planned_agents"])
