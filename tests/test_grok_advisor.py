import pytest

from integrations.grok_advisor import analyze_snapshot


@pytest.mark.asyncio
async def test_grok_is_disabled_without_key(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    result = await analyze_snapshot({"symbol": "EURUSD", "timeframe": "M5"})
    assert result["status"] == "disabled"
    assert result["advisory_only"] is True
    assert result["execution_authority"] is False


@pytest.mark.asyncio
async def test_grok_rejects_empty_snapshot():
    with pytest.raises(ValueError):
        await analyze_snapshot({})