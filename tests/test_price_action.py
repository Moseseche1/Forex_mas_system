from agents.price_action import analyze_price_action
from agents.engine import analyze_market

def test_price_action_exposes_persistence_structure_and_volatility():
    closes=[1.0+i*.001 for i in range(40)]
    result=analyze_price_action(closes)
    assert result["trend_persistence"]["state"]=="long"
    assert result["trend_persistence"]["efficiency_ratio"]>0
    assert "market_structure" in result and result["realized_volatility"]["sample_bars"]==20

def test_engine_includes_independent_price_action_specialists():
    result=analyze_market([1.0+i*.001 for i in range(40)],max_bar_volatility=1)
    assert "trend_persistence" in result["agents"]
    assert "market_structure" in result["agents"]
    assert len(result["agents"]["portfolio"]["votes"])==3
    assert result["execution"]["live_orders_sent"] is False
