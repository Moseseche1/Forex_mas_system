from datetime import datetime, timezone, timedelta
import pytest

from paper.exits import evaluate_candle_exit
from paper.daily_risk import DailyRiskLedger
from core.backtest import run_backtest
from paper.engine import PaperExecutionStore
from fastapi.testclient import TestClient
import main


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

def test_paper_store_processes_stop_exit_once_and_updates_equity(tmp_path):
    store = PaperExecutionStore(str(tmp_path / "paper.sqlite3"))
    opened = store.place_order({
        "idempotency_key": "candle-exit-0001", "symbol": "EURUSD", "side": "long",
        "initial_equity": 1000, "risk_fraction": 0.01, "entry_price": 1.1,
        "stop_price": 1.098, "target_price": 1.104, "tick_size": 0.0001,
        "tick_value_per_lot": 10, "volume_min": 0.01, "volume_max": 10,
        "volume_step": 0.01, "estimated_cost_per_lot": 0,
        "max_drawdown": 0.03, "max_portfolio_risk_fraction": 0.03, "max_open_positions": 5
    })["order"]
    candle = {"open": 1.1, "high": 1.105, "low": 1.097, "close": 1.101}
    first = store.process_candle("EURUSD", "M5", "2026-12-12T10:05:00+02:00", candle)
    assert first["duplicate_candle"] is False
    assert first["closed_orders"][0]["order_id"] == opened["order_id"]
    assert first["closed_orders"][0]["close_reason"] == "stop_loss"
    assert first["account"]["open_positions"] == 0
    replay = store.process_candle("EURUSD", "M5", "2026-12-12T10:05:00+02:00", candle)
    assert replay["duplicate_candle"] is True
    assert replay["closed_orders"] == []

def test_historical_backtest_endpoint_uses_read_only_market_candles(monkeypatch):
    candles = []
    for i in range(60):
        price = 1.1 + i * 0.0001
        candles.append({"timestamp": f"2026-12-12T{i:02d}:00:00Z", "open": price,
                        "high": price + 0.0002, "low": price - 0.0001,
                        "close": price + 0.0001, "volume": 10, "source": "oanda"})

    async def fake_history(symbol, granularity, count):
        return candles[:count]

    monkeypatch.setattr(main.market_data_service, "get_historical_data", fake_history)
    client = TestClient(main.app)
    response = client.post("/backtest/historical", json={
        "symbol": "EURUSD", "granularity": "H1", "count": 60, "fast": 3, "slow": 8,
        "spread": 0, "slippage": 0, "commission_per_lot": 0
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == "oanda"
    assert body["bars_received"] == 60
    assert body["backtest"]["assumptions"]["live_orders_sent"] is False
