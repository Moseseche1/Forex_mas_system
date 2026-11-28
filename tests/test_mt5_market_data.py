from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from services.mt5_market_data import MT5MarketDataError, MT5MarketDataService


class FakeMT5Rates:
    TIMEFRAME_M15 = 15
    TIMEFRAME_H1 = 60
    TIMEFRAME_H4 = 240

    def __init__(self, rates):
        self.rates = rates
        self.calls = []
        self.info = SimpleNamespace(visible=True)

    def symbol_info(self, symbol):
        return self.info if symbol in {"EURUSD", "GBPUSD"} else None

    def symbol_select(self, symbol, enabled):
        return True

    def copy_rates_from_pos(self, symbol, timeframe, start_pos, count):
        self.calls.append((symbol, timeframe, start_pos, count))
        return self.rates[:count]

    def last_error(self):
        return (0, "ok")


class FakeGateway:
    def __init__(self, mt5, mode="demo"):
        self.mt5 = mt5
        self.mode = mode

    def connect(self):
        return {"broker": "Exness", "mode": self.mode}


def make_rates(start_epoch=1767225600, count=60, step=900):
    rows = []
    for i in range(count):
        price = 1.10 + i * 0.0001
        rows.append({
            "time": start_epoch + i * step,
            "open": price, "high": price + 0.0005,
            "low": price - 0.0005, "close": price + 0.0001,
            "tick_volume": 100 + i, "spread": 12, "real_volume": 0,
        })
    return rows


def test_fetches_only_completed_bars_and_starts_at_position_one():
    now = datetime.fromtimestamp(1767225600 + 60 * 900, tz=timezone.utc)
    mt5 = FakeMT5Rates(make_rates(count=61))
    service = MT5MarketDataService(FakeGateway(mt5), clock=lambda: now)
    result = service.fetch_completed_candles("EURUSD", "M15", 61)
    assert mt5.calls == [("EURUSD", mt5.TIMEFRAME_M15, 1, 60)]
    assert result["read_only"] is True
    assert result["broker_order_sent"] is False
    assert result["completed_bars_only"] is True
    assert result["returned_count"] == 60
    assert result["data_stale"] is False
    assert result["candles"][-1]["timestamp"].tzinfo is timezone.utc


def test_rejects_symbols_outside_frozen_universe():
    service = MT5MarketDataService(FakeGateway(FakeMT5Rates(make_rates())))
    with pytest.raises(MT5MarketDataError):
        service.fetch_completed_candles("USDJPY", "H1", 50)


def test_rejects_unknown_demo_mode():
    service = MT5MarketDataService(
        FakeGateway(FakeMT5Rates(make_rates()), mode="real"))
    with pytest.raises(MT5MarketDataError):
        service.fetch_completed_candles("EURUSD", "M15", 50)


def test_rejects_ambiguous_or_implicit_symbol_map():
    with pytest.raises(ValueError):
        MT5MarketDataService(FakeGateway(FakeMT5Rates(make_rates())),
                             symbol_map={"EURUSD": "EURUSD", "GBPUSD": "EURUSD"})


def test_rejects_bad_timeframe_and_count():
    service = MT5MarketDataService(FakeGateway(FakeMT5Rates(make_rates())))
    with pytest.raises(MT5MarketDataError):
        service.fetch_completed_candles("EURUSD", "M5", 50)
    with pytest.raises(MT5MarketDataError):
        service.fetch_completed_candles("EURUSD", "H1", 10)


def test_rejects_malformed_ohlc():
    rows = make_rates()
    rows[0]["high"] = 0.5
    service = MT5MarketDataService(
        FakeGateway(FakeMT5Rates(rows)),
        clock=lambda: datetime.fromtimestamp(1767225600 + 100000, tz=timezone.utc))
    with pytest.raises(MT5MarketDataError):
        service.fetch_completed_candles("EURUSD", "M15", 60)
