from datetime import datetime, timezone

from scripts.validate_exness_data import run_validation, validate_symbol


class FakeInstrumentProvider:
    def __init__(self, instrument=None):
        self.instrument = instrument or {
            "research_eligible": True, "validation_errors": [],
            "bid": 1.1, "ask": 1.1001, "spread_pips": 1.0,
        }

    def inspect_symbol(self, symbol):
        return self.instrument


class FakeMarketDataProvider:
    def __init__(self, *, quote=None, candles=None):
        self._quote = quote or {
            "symbol": "EURUSDm", "source": "metatrader5_local_terminal",
            "is_fresh": True, "quote_age_seconds": 1.0,
            "bid": 1.1, "ask": 1.1001, "mid": 1.10005,
        }
        self._candles = candles

    def quote(self, symbol):
        return self._quote

    def candles(self, symbol, timeframe, count):
        if self._candles is not None:
            return self._candles
        now = int(datetime.now(timezone.utc).timestamp())
        return {
            "bars": [
                {"time_unix": now - (10 - i) * 300, "timestamp": "test"}
                for i in range(10)
            ],
            "returned_count": 10, "gap_count": 0,
            "validation_errors": [], "data_quality": "valid",
        }


def test_healthy_exness_snapshot_passes_and_never_enables_execution():
    report = run_validation(
        ("EURUSDm",), ("M5",),
        instrument_provider=FakeInstrumentProvider(),
        market_data_provider=FakeMarketDataProvider(),
    )
    assert report["status"] == "PASS"
    assert report["results"][0]["timeframes"]["M5"]["status"] == "PASS"
    assert report["live_execution_enabled"] is False
    assert report["orders_submitted"] == 0


def test_stale_quote_fails_validation():
    quote = {
        "symbol": "EURUSDm", "source": "metatrader5_local_terminal",
        "is_fresh": False, "quote_age_seconds": 99,
        "bid": 1.1, "ask": 1.1001,
    }
    result = validate_symbol(
        "EURUSDm", instrument_provider=FakeInstrumentProvider(),
        market_data_provider=FakeMarketDataProvider(quote=quote),
        timeframes=("M5",),
    )
    assert result["status"] == "FAIL"
    assert any(c["name"] == "live_quote_freshness" and c["status"] == "FAIL" for c in result["checks"])


def test_wide_spread_fails_validation():
    instrument = {
        "research_eligible": True, "validation_errors": [],
        "bid": 1.1, "ask": 1.101, "spread_pips": 10.0,
    }
    result = validate_symbol(
        "EURUSDm", instrument_provider=FakeInstrumentProvider(instrument),
        market_data_provider=FakeMarketDataProvider(),
        timeframes=("M5",),
    )
    assert result["status"] == "FAIL"


def test_invalid_candle_integrity_fails_validation():
    candles = {
        "bars": [{"time_unix": int(datetime.now(timezone.utc).timestamp()) - 300}],
        "returned_count": 1, "gap_count": 0,
        "validation_errors": ["duplicate_candle_timestamps"], "data_quality": "degraded",
    }
    result = validate_symbol(
        "EURUSDm", instrument_provider=FakeInstrumentProvider(),
        market_data_provider=FakeMarketDataProvider(candles=candles),
        timeframes=("M5",),
    )
    assert result["status"] == "FAIL"
    assert result["timeframes"]["M5"]["status"] == "FAIL"


def test_old_latest_candle_fails_freshness():
    old = int(datetime.now(timezone.utc).timestamp()) - 3600
    candles = {
        "bars": [{"time_unix": old} for _ in range(10)],
        "returned_count": 10, "gap_count": 0,
        "validation_errors": [], "data_quality": "valid",
    }
    result = validate_symbol(
        "EURUSDm", instrument_provider=FakeInstrumentProvider(),
        market_data_provider=FakeMarketDataProvider(candles=candles),
        timeframes=("M5",),
    )
    assert result["timeframes"]["M5"]["status"] == "FAIL"


def test_missing_instrument_economics_fails_closed():
    instrument = {
        "research_eligible": False,
        "validation_errors": ["invalid_loss_tick_value"],
        "bid": 1.1, "ask": 1.1001, "spread_pips": 1.0,
    }
    result = validate_symbol(
        "EURUSDm", instrument_provider=FakeInstrumentProvider(instrument),
        market_data_provider=FakeMarketDataProvider(),
        timeframes=("M5",),
    )
    assert result["status"] == "FAIL"
