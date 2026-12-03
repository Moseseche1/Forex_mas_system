from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from services.mt5_instrument_intelligence import (
    InstrumentIntelligenceUnavailable,
    MT5InstrumentIntelligence,
)


def fx_symbol(name="EURUSD", **overrides):
    values = dict(
        name=name,
        currency_base="EUR",
        currency_profit="USD",
        currency_margin="USD",
        point=0.00001,
        digits=5,
        trade_tick_size=0.00001,
        trade_tick_value_loss=1.0,
        trade_tick_value=1.0,
        trade_contract_size=100000.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        trade_mode=4,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeMT5:
    SYMBOL_TRADE_MODE_DISABLED = 0

    def __init__(self, symbols):
        self.symbols = symbols
        self.closed = False

    def initialize(self):
        return True

    def terminal_info(self):
        return SimpleNamespace(connected=True, company="Exness", name="Exness-MT5Trial")

    def symbols_get(self):
        return self.symbols

    def symbol_info(self, symbol):
        return next((item for item in self.symbols if item.name == symbol), None)

    def symbol_info_tick(self, symbol):
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        return SimpleNamespace(bid=1.10000, ask=1.10012, time_msc=now_ms)

    def shutdown(self):
        self.closed = True

    def last_error(self):
        return (-1, "fake error")


def test_discovers_only_fx_symbols_and_reads_contract_metadata():
    fx = fx_symbol("EURUSD")
    index = fx_symbol("US30", currency_base="", currency_profit="")
    gold = fx_symbol("XAUUSD", currency_base="XAU", currency_profit="USD")
    fake = FakeMT5([fx, index, gold])
    result = MT5InstrumentIntelligence(fake).discover_fx()
    assert result["symbol_count"] == 1
    instrument = result["instruments"][0]
    assert instrument["symbol"] == "EURUSD"
    assert instrument["trade_tick_size"] == pytest.approx(0.00001)
    assert instrument["trade_tick_value_loss"] == pytest.approx(1.0)
    assert instrument["volume_min"] == pytest.approx(0.01)
    assert instrument["volume_step"] == pytest.approx(0.01)
    assert instrument["research_eligible"] is True
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0
    assert fake.closed


def test_suffix_symbols_are_preserved_and_exactly_inspectable():
    symbol = fx_symbol("EURUSDm")
    result = MT5InstrumentIntelligence(FakeMT5([symbol])).inspect_symbol("EURUSDm")
    assert result["symbol"] == "EURUSDm"
    assert result["research_eligible"] is True


@pytest.mark.parametrize(
    "override,expected",
    [
        ({"trade_tick_size": 0}, "invalid_trade_tick_size"),
        ({"trade_tick_value_loss": 0, "trade_tick_value": 0}, "invalid_loss_tick_value"),
        ({"trade_contract_size": 0}, "invalid_contract_size"),
        ({"volume_step": 0}, "invalid_volume_constraints"),
        ({"trade_mode": 0}, "symbol_not_tradable"),
    ],
)
def test_invalid_broker_metadata_blocks_instrument(override, expected):
    result = MT5InstrumentIntelligence(FakeMT5([fx_symbol(**override)])).discover_fx()
    assert result["research_eligible_count"] == 0
    assert expected in result["instruments"][0]["validation_errors"]


def test_generic_tick_value_fallback_is_explicitly_tagged():
    result = MT5InstrumentIntelligence(
        FakeMT5([fx_symbol(trade_tick_value_loss=0, trade_tick_value=0.8)])
    ).discover_fx()
    instrument = result["instruments"][0]
    assert instrument["research_eligible"] is False
    assert instrument["trade_tick_value_loss"] == pytest.approx(0.8)
    assert instrument["tick_value_source"] == "generic_fallback"
    assert "loss_side_tick_value_unavailable_generic_fallback_only" in instrument["validation_errors"]


def test_missing_quote_blocks_instrument():
    fake = FakeMT5([fx_symbol()])
    fake.symbol_info_tick = lambda symbol: None
    instrument = MT5InstrumentIntelligence(fake).discover_fx()["instruments"][0]
    assert instrument["research_eligible"] is False
    assert "invalid_or_missing_quote" in instrument["validation_errors"]


def test_stale_quote_blocks_instrument():
    fake = FakeMT5([fx_symbol()])
    fake.symbol_info_tick = lambda symbol: SimpleNamespace(
        bid=1.1, ask=1.1001, time_msc=1
    )
    instrument = MT5InstrumentIntelligence(fake).discover_fx()["instruments"][0]
    assert instrument["research_eligible"] is False
    assert "stale_or_future_quote" in instrument["validation_errors"]


def test_unavailable_symbol_raises_and_terminal_is_shutdown():
    fake = FakeMT5([fx_symbol()])
    with pytest.raises(InstrumentIntelligenceUnavailable):
        MT5InstrumentIntelligence(fake).inspect_symbol("GBPUSD")
    assert fake.closed


def test_invalid_symbol_input_rejected_before_terminal_access():
    with pytest.raises(ValueError):
        MT5InstrumentIntelligence(FakeMT5([])).inspect_symbol("  ")
