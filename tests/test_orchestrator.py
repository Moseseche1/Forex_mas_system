import pytest

from agents.orchestrator import ResearchOrchestrator


def rising_prices():
    return [1.0 + i * 0.001 for i in range(40)]


def test_research_cycle_is_persisted_and_never_authorizes_execution(tmp_path):
    path = str(tmp_path / "research.sqlite3")
    orchestrator = ResearchOrchestrator(path)
    result = orchestrator.evaluate_cycle(
        symbol="eurusd",
        timeframe="m15",
        closes=rising_prices(),
    )

    assert result["symbol"] == "EURUSD"
    assert result["timeframe"] == "M15"
    assert result["execution"]["mode"] == "research_only"
    assert result["execution"]["execution_authorized"] is False
    assert result["execution"]["broker_order_sent"] is False

    reopened = ResearchOrchestrator(path)
    history = reopened.list_cycles()
    assert len(history) == 1
    assert history[0]["cycle_id"] == result["cycle_id"]


def test_risk_veto_remains_no_trade(tmp_path):
    orchestrator = ResearchOrchestrator(str(tmp_path / "research.sqlite3"))
    result = orchestrator.evaluate_cycle(
        symbol="EURUSD",
        timeframe="H1",
        closes=rising_prices(),
        current_drawdown=0.03,
    )
    assert result["decision"] == "no_trade"
    assert result["agents"]["risk"]["trade_veto"] is True
    assert result["execution"]["broker_order_sent"] is False


@pytest.mark.parametrize("symbol", ["EURUSDx", "EUR", "123456", "EUR/GBP"])
def test_rejects_invalid_symbol(symbol, tmp_path):
    orchestrator = ResearchOrchestrator(str(tmp_path / "research.sqlite3"))
    with pytest.raises(ValueError):
        orchestrator.evaluate_cycle(
            symbol=symbol,
            timeframe="M5",
            closes=rising_prices(),
        )


def test_cycle_history_limit_is_bounded(tmp_path):
    orchestrator = ResearchOrchestrator(str(tmp_path / "research.sqlite3"))
    with pytest.raises(ValueError):
        orchestrator.list_cycles(limit=0)
    with pytest.raises(ValueError):
        orchestrator.list_cycles(limit=501)
