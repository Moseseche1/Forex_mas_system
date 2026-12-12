from datetime import datetime, timezone, timedelta
import pytest

from paper.exits import evaluate_candle_exit
from paper.daily_risk import DailyRiskLedger
from core.backtest import run_backtest


def order(side="long", stop=1.098, target=1.104):
    return {"side": side, "stop_price": stop, "target_price": target}


def test_long_stop_exit_wins_when_stop_and_target_both_touched():
    result = evaluate_candle_exit(order(), {"open": 1.1, "high": 1.105, "low": 1.097, "close": 1.101})
    assert result["reason"] == "stop_loss"
    assert result["exit_price"] == 1.098


def test_short_stop_exit_wins_when_both_levels_touched():
    result = evaluate_candle_exit(order("short", 1.102, 1.096),
                                  {"open": 1.1, "high": 1.104, "low": 1.094, "close": 1.099})
    assert result["reason"] == "stop_loss"
    assert result["exit_price"] == 1.102


def test_stop_gap_fills_at_worse_open():
    result = evaluate_candle_exit(order(), {"open": 1.095, "high": 1.097, "low": 1.09, "close": 1.092})
    assert result["exit_price"] == 1.095


def test_target_gap_does_not_assume_price_improvement():
    result = evaluate_candle_exit(order(), {"open": 1.106, "high": 1.108, "low": 1.105, "close": 1.107})
    assert result["exit_price"] == 1.104
    assert result["reason"] == "take_profit"


def test_candle_without_level_touch_has_no_exit():
    assert evaluate_candle_exit(order(), {"open": 1.1, "high": 1.102, "low": 1.099, "close": 1.101}) is None


def test_invalid_candle_is_rejected():
    with pytest.raises(ValueError):
        evaluate_candle_exit(order(), {"open": 1.1, "high": 1.0, "low": 1.09, "close": 1.1})


def test_daily_loss_ledger_halts_at_limit_and_stays_halted(tmp_path):
    ledger = DailyRiskLedger(str(tmp_path / "risk.sqlite3"))
    day = datetime(2026, 12, 12, 9, tzinfo=timezone(timedelta(hours=2)))
    first = ledger.mark_equity(day, 1000, 0.02)
    assert first["entries_halted"] is False
    within_limit = ledger.mark_equity(day + timedelta(hours=2), 985, 0.02)
    assert within_limit["daily_loss_fraction"] == pytest.approx(0.015)
    assert within_limit["entries_halted"] is False
    breached = ledger.mark_equity(day + timedelta(hours=3), 979, 0.02)
    assert breached["entries_halted"] is True
    recovered = ledger.mark_equity(day + timedelta(hours=4), 999, 0.02)
    assert recovered["entries_halted"] is True
    with pytest.raises(ValueError, match="halted"):
        ledger.assert_entry_allowed(day + timedelta(hours=4), 0.02)


def test_daily_ledger_persists_and_resets_only_on_next_broker_day(tmp_path):
    path = str(tmp_path / "risk.sqlite3")
    first = DailyRiskLedger(path)
    day = datetime(2026, 12, 12, 22, tzinfo=timezone.utc)
    first.mark_equity(day, 1000, 0.02)
    first.mark_equity(day + timedelta(minutes=10), 979, 0.02)
    recovered = DailyRiskLedger(path)
    next_day = recovered.mark_equity(day + timedelta(days=1), 979, 0.02)
    assert next_day["broker_day"] == "2026-12-13"
    assert next_day["starting_equity"] == 979
    assert next_day["entries_halted"] is False


def test_daily_ledger_rejects_stale_or_naive_broker_time(tmp_path):
    ledger = DailyRiskLedger(str(tmp_path / "risk.sqlite3"))
    day = datetime(2026, 12, 12, tzinfo=timezone.utc)
    ledger.mark_equity(day + timedelta(days=1), 1000, 0.02)
    with pytest.raises(ValueError, match="stale"):
        ledger.mark_equity(day, 1000, 0.02)
    with pytest.raises(ValueError, match="timezone-aware"):
        ledger.mark_equity(datetime(2026, 12, 12), 1000, 0.02)


def test_daily_loss_limit_cannot_change_mid_day(tmp_path):
    ledger = DailyRiskLedger(str(tmp_path / "risk.sqlite3"))
    day = datetime(2026, 12, 12, tzinfo=timezone.utc)
    ledger.mark_equity(day, 1000, 0.02)
    with pytest.raises(ValueError, match="cannot change"):
        ledger.mark_equity(day + timedelta(hours=1), 990, 0.01)


def test_historical_ohlc_replay_uses_stop_first_intrabar_assumption():
    bars = [
        {"open": 1.1000, "high": 1.1010, "low": 1.0990, "close": 1.1005},
        {"open": 1.1000, "high": 1.1060, "low": 1.0940, "close": 1.1010},
        {"open": 1.1010, "high": 1.1020, "low": 1.1000, "close": 1.1010},
    ]
    result = run_backtest(bars, [1, 0, 0], initial_equity=1000, risk_fraction=0.01,
                          stop_distance=0.002, reward_risk=2, tick_size=0.0001,
                          tick_value_per_lot=10, volume_min=0.01, volume_max=10,
                          volume_step=0.01, spread=0, slippage=0, commission_per_lot=0)
    assert result["trade_count"] == 1
    assert result["trades"][0]["exit_reason"] == "stop"
    assert result["assumptions"]["intrabar_conflict"] == "stop takes precedence"
