from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from services.mt5_market_data import MT5MarketDataProvider, MT5MarketDataUnavailable


class FakeMT5:
    TIMEFRAME_M5 = 5
    def __init__(self, rates=None, tick=None, info=True):
        self.rates = rates if rates is not None else []
        self.tick = tick or SimpleNamespace(
            bid=1.1, ask=1.1001,
            time_msc=int(datetime.now(timezone.utc).timestamp() * 1000),
        )
        self.info = SimpleNamespace(name="EURUSDm") if info else None
        self.closed = False
        self.request = None

    def initialize(self): return True
    def terminal_info(self): return SimpleNamespace(connected=True, company="Exness", name="Exness-Demo")
    def symbol_info(self, symbol): return self.info if symbol == "EURUSDm" else None
    def symbol_info_tick(self, symbol): return self.tick
    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        self.request = (symbol, timeframe, start, count)
        return self.rates
    def shutdown(self): self.closed = True
    def last_error(self): return (-1, "fake")


def bar(ts, **overrides):
    values = dict(time=ts, open=1.1, high=1.2, low=1.0, close=1.15, tick_volume=42, spread=12)
    values.update(overrides)
    return values


def test_quote_returns_exact_suffix_symbol_and_freshness():
    fake = FakeMT5()
    result = MT5MarketDataProvider(fake).quote("EURUSDm")
    assert result["symbol"] == "EURUSDm"
    assert result["is_fresh"] is True
    assert result["live_execution_enabled"] is False
    assert fake.closed


def test_stale_quote_is_not_research_eligible():
    stale = SimpleNamespace(bid=1.1, ask=1.1001, time_msc=1000)
    result = MT5MarketDataProvider(FakeMT5(tick=stale)).quote("EURUSDm")
    assert result["is_fresh"] is False
    assert result["research_eligible"] is False


def test_candles_exclude_forming_bar_and_validate_ohlc():
    now = int(datetime.now(timezone.utc).timestamp())
    fake = FakeMT5([bar(now - 600), bar(now - 300)])
    result = MT5MarketDataProvider(fake).candles("EURUSDm", "M5", 10)
    assert fake.request == ("EURUSDm", FakeMT5.TIMEFRAME_M5, 1, 10)
    assert result["returned_count"] == 2
    assert result["closed_candles_only"] is True
    assert result["data_quality"] == "valid"
    assert fake.closed


def test_invalid_ohlc_is_rejected_and_reported():
    now = int(datetime.now(timezone.utc).timestamp())
    fake = FakeMT5([bar(now - 300, high=1.0)])
    with pytest.raises(MT5MarketDataUnavailable):
        MT5MarketDataProvider(fake).candles("EURUSDm", count=10)
    assert fake.closed


def test_duplicate_timestamps_are_flagged():
    now = int(datetime.now(timezone.utc).timestamp())
    fake = FakeMT5([bar(now - 300), bar(now - 300)])
    result = MT5MarketDataProvider(fake).candles("EURUSDm", count=10)
    assert "duplicate_candle_timestamps" in result["validation_errors"]


def test_invalid_timeframe_and_count_rejected_before_terminal():
    fake = FakeMT5()
    provider = MT5MarketDataProvider(fake)
    with pytest.raises(ValueError): provider.candles("EURUSDm", "M2", 10)
    with pytest.raises(ValueError): provider.candles("EURUSDm", "M5", 5)
    assert fake.closed is False


def test_unknown_symbol_fails_closed():
    fake = FakeMT5(info=False)
    with pytest.raises(MT5MarketDataUnavailable):
        MT5MarketDataProvider(fake).quote("EURUSDm")
    assert fake.closed

def test_future_quote_timestamp_is_not_fresh_or_eligible():
    future = SimpleNamespace(bid=1.1, ask=1.1001,
        time_msc=int((datetime.now(timezone.utc).timestamp() + 120) * 1000))
    result = MT5MarketDataProvider(FakeMT5(tick=future)).quote("EURUSDm")
    assert result["is_fresh"] is False
    assert result["research_eligible"] is False
    assert result["quote_status"] == "future_timestamp"
    assert result["freshness_reason"] == "quote_timestamp_is_in_the_future"


def test_quote_reports_staleness_reason_and_limit():
    stale = SimpleNamespace(bid=1.1, ask=1.1001, time_msc=1000)
    result = MT5MarketDataProvider(FakeMT5(tick=stale), max_quote_age_seconds=10).quote("EURUSDm")
    assert result["quote_status"] == "stale"
    assert result["freshness_reason"] == "quote_exceeds_configured_age_limit"
    assert result["max_quote_age_seconds"] == 10


def test_candle_response_reports_latest_history_freshness():
    now = int(datetime.now(timezone.utc).timestamp())
    result = MT5MarketDataProvider(FakeMT5([bar(now - 300)])).candles("EURUSDm", "M5", 10)
    assert result["history_fresh"] is True
    assert result["latest_candle_timestamp"]
    assert result["latest_candle_age_seconds"] >= 0
