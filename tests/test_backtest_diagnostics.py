import math
import pytest
from core.backtest import run_backtest

def sample():
    return [
        {"open":1.1000,"high":1.1005,"low":1.0995,"close":1.1000},
        {"open":1.1000,"high":1.1010,"low":1.0990,"close":1.1002},
        {"open":1.1002,"high":1.1040,"low":1.1000,"close":1.1030},
        {"open":1.1030,"high":1.1040,"low":1.1020,"close":1.1030},
    ]

def test_backtest_reports_r_multiple_expectancy_and_loss_streak():
    result=run_backtest(sample(),[1,0,0,0],stop_distance=.001,reward_risk=2)
    assert result["trade_count"]==1
    trade=result["trades"][0]
    assert trade["risk_amount"]>0
    assert trade["r_multiple"]==pytest.approx(trade["net_pnl"]/trade["risk_amount"])
    assert result["expectancy_r"]==pytest.approx(trade["r_multiple"])
    assert result["max_consecutive_losses"]==0
    assert "total_commission" in result

def test_backtest_rejects_non_finite_parameters_and_boolean_signals():
    with pytest.raises(ValueError,match="finite"):
        run_backtest(sample(),[0,0,0,0],initial_equity=math.nan)
    with pytest.raises(ValueError,match="integer"):
        run_backtest(sample(),[True,0,0,0])
