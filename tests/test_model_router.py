import asyncio

from integrations import model_router


def test_router_requires_two_providers(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = asyncio.run(model_router.route_analysis({"symbol": "EURUSD"}))
    assert result["decision"] == "no_trade"
    assert result["status"] == "insufficient_providers"
    assert result["execution_authority"] is False


def test_router_requires_two_aligned_adequate_votes(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-xai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("XAI_MODEL", "test-xai-model")
    monkeypatch.setenv("OPENAI_MODEL", "test-openai-model")
    async def fake_call(provider, snapshot, timeout):
        direction = "long" if provider["name"] == "xai" else "short"
        return {"provider": provider["name"], "model": provider["model"], "decision": direction,
                "confidence": 0.8, "rationale": "test", "risk_flags": [], "data_quality": "adequate"}
    monkeypatch.setattr(model_router, "_call_provider", fake_call)
    result = asyncio.run(model_router.route_analysis({"symbol": "EURUSD"}))
    assert result["status"] == "no_consensus"
    assert result["decision"] == "no_trade"
    assert result["live_orders_sent"] is False


def test_router_accepts_two_aligned_votes_as_research_only(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-xai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("XAI_MODEL", "test-xai-model")
    monkeypatch.setenv("OPENAI_MODEL", "test-openai-model")
    async def fake_call(provider, snapshot, timeout):
        return {"provider": provider["name"], "model": provider["model"], "decision": "long",
                "confidence": 0.8, "rationale": "test", "risk_flags": [], "data_quality": "adequate"}
    monkeypatch.setattr(model_router, "_call_provider", fake_call)
    result = asyncio.run(model_router.route_analysis({"symbol": "EURUSD"}))
    assert result["status"] == "research_consensus"
    assert result["decision"] == "long"
    assert result["advisory_only"] is True
    assert result["execution_authority"] is False