from datetime import datetime, timezone
from math import exp, sin, cos
import pytest

from services.portfolio_stress import PortfolioHistoricalStress


NOW = datetime.now(timezone.utc)
INTERVAL = 300
START = int(NOW.timestamp()) - 200 * INTERVAL


def snapshot(positions, **updates):
    data = {
        "account": {"equity": 10000.0, "currency": "USD"},
        "positions": positions,
        "portfolio_evidence_verified": False,
    }
    data.update(updates)
    return data


def market():
    instruments = {
        "EURUSDm": {"currency_base": "EUR", "currency_profit": "USD",
                    "trade_contract_size": 100000, "research_eligible": True},
        "GBPUSDm": {"currency_base": "GBP", "currency_profit": "USD",
                    "trade_contract_size": 100000, "research_eligible": True},
    }
    quotes = {
        "EURUSDm": {"bid": 1.10, "ask": 1.1002, "quote_age_seconds": 1,
                    "is_fresh": True, "source": "metatrader5_local_terminal"},
        "GBPUSDm": {"bid": 1.25, "ask": 1.2502, "quote_age_seconds": 1,
                    "is_fresh": True, "source": "metatrader5_local_terminal"},
    }
    return instruments, quotes


def candle(closes, *, offset=0, captured=None, source="metatrader5_local_terminal",
           closed=True, quality="valid", errors=None):
    return {
        "timeframe": "M5", "interval_seconds": INTERVAL,
        "bars": [{"time_unix": START + offset + i * INTERVAL, "close": price}
                 for i, price in enumerate(closes)],
        "source": source, "closed_candles_only": closed,
        "data_quality": quality, "validation_errors": errors or [],
        "captured_at": (captured or NOW).isoformat(),
    }


def prices(returns):
    result = [1.0]
    for value in returns:
        result.append(result[-1] * exp(value))
    return result


def run(positions, eur_returns, gbp_returns, **kwargs):
    instruments, quotes = market()
    candles = {
        "EURUSDm": candle(prices(eur_returns)),
        "GBPUSDm": candle(prices(gbp_returns)),
    }
    return PortfolioHistoricalStress.analyze(
        snapshot(positions), instruments, quotes, candles,
        timeframe="M5", now=NOW, **kwargs,
    )


POSITIONS = [
    {"symbol": "EURUSDm", "side": "buy", "volume": 0.1, "entry_price": 1.10},
    {"symbol": "GBPUSDm", "side": "buy", "volume": 0.1, "entry_price": 1.25},
]


def test_synchronized_adverse_scenario_produces_negative_portfolio_pnl():
    returns = [-0.002 * (1 + 0.2 * sin(i * 0.2)) for i in range(130)]
    result = run(POSITIONS, returns, returns)
    assert result["status"] == "calculated_historical_diagnostic_only"
    assert result["scenario_count"] == 130
    assert result["worst_historical_scenario"]["pnl_account_currency"] < 0
    assert result["approval_ready"] is False
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0


def test_short_positions_benefit_from_negative_price_returns():
    returns = [-0.001 * (1 + 0.2 * sin(i * 0.2)) for i in range(130)]
    shorts = [
        {"symbol": "EURUSDm", "side": "sell", "volume": 0.1, "entry_price": 1.10},
        {"symbol": "GBPUSDm", "side": "sell", "volume": 0.1, "entry_price": 1.25},
    ]
    result = run(shorts, returns, returns)
    assert result["worst_historical_scenario"]["pnl_account_currency"] > 0


def test_exact_timestamp_alignment_blocks_non_overlapping_history():
    returns = [0.001 * sin(i * .3) for i in range(130)]
    instruments, quotes = market()
    candles = {"EURUSDm": candle(prices(returns)),
               "GBPUSDm": candle(prices(returns), offset=1)}
    result = PortfolioHistoricalStress.analyze(
        snapshot(POSITIONS), instruments, quotes, candles,
        timeframe="M5", min_scenarios=100, now=NOW,
    )
    assert result["status"] == "blocked_insufficient_synchronized_scenarios"
    assert result["scenario_count"] == 0


def test_missing_bars_are_not_forward_filled():
    returns = [0.001 * sin(i * .3) for i in range(150)]
    instruments, quotes = market()
    eur = candle(prices(returns))
    gbp = candle(prices(returns))
    gbp["bars"].pop(40)
    result = PortfolioHistoricalStress.analyze(
        snapshot(POSITIONS), instruments, quotes,
        {"EURUSDm": eur, "GBPUSDm": gbp},
        timeframe="M5", min_scenarios=100, now=NOW,
    )
    assert result["status"] == "calculated_historical_diagnostic_only"
    assert result["scenario_count"] < 150


def test_insufficient_history_blocks():
    returns = [0.001 * sin(i * .3) for i in range(40)]
    result = run(POSITIONS, returns, returns)
    assert result["status"] == "blocked_insufficient_synchronized_scenarios"


@pytest.mark.parametrize("source,closed,quality,reason", [
    ("oanda", True, "valid", "non_mt5_candle_source"),
    ("metatrader5_local_terminal", False, "valid", "forming_or_unverified_candles"),
    ("metatrader5_local_terminal", True, "degraded", "degraded_or_invalid_candles"),
])
def test_untrusted_candles_block(source, closed, quality, reason):
    returns = [0.001 * sin(i * .3) for i in range(130)]
    instruments, quotes = market()
    candles = {
        "EURUSDm": candle(prices(returns), source=source, closed=closed, quality=quality),
        "GBPUSDm": candle(prices(returns)),
    }
    result = PortfolioHistoricalStress.analyze(
        snapshot(POSITIONS), instruments, quotes, candles,
        timeframe="M5", now=NOW,
    )
    assert result["status"] == "blocked_invalid_market_data"
    assert any(reason in item for item in result["blocking_reasons"])


def test_stale_quote_blocks_stress():
    returns = [0.001 * sin(i * .3) for i in range(130)]
    instruments, quotes = market()
    quotes["EURUSDm"]["quote_age_seconds"] = 99
    result = PortfolioHistoricalStress.analyze(
        snapshot(POSITIONS), instruments, quotes,
        {"EURUSDm": candle(prices(returns)), "GBPUSDm": candle(prices(returns))},
        timeframe="M5", now=NOW,
    )
    assert result["status"] == "blocked_incomplete_position_inputs"


def test_missing_account_currency_blocks():
    returns = [0.001 * sin(i * .3) for i in range(130)]
    instruments, quotes = market()
    result = PortfolioHistoricalStress.analyze(
        snapshot(POSITIONS, account={"equity": 10000, "currency": None}),
        instruments, quotes,
        {"EURUSDm": candle(prices(returns)), "GBPUSDm": candle(prices(returns))},
        timeframe="M5", now=NOW,
    )
    assert result["status"] == "blocked_account_currency_unavailable"


def test_duplicate_candle_timestamps_block():
    returns = [0.001 * sin(i * .3) for i in range(130)]
    instruments, quotes = market()
    eur = candle(prices(returns))
    eur["bars"][50]["time_unix"] = eur["bars"][49]["time_unix"]
    result = PortfolioHistoricalStress.analyze(
        snapshot(POSITIONS), instruments, quotes,
        {"EURUSDm": eur, "GBPUSDm": candle(prices(returns))},
        timeframe="M5", now=NOW,
    )
    assert result["status"] == "blocked_invalid_market_data"
    assert any("duplicate_candle_timestamps" in item for item in result["blocking_reasons"])


def test_nonfinite_price_is_blocked():
    returns = [0.001 * sin(i * .3) for i in range(130)]
    instruments, quotes = market()
    eur = candle(prices(returns))
    eur["bars"][20]["close"] = float("nan")
    result = PortfolioHistoricalStress.analyze(
        snapshot(POSITIONS), instruments, quotes,
        {"EURUSDm": eur, "GBPUSDm": candle(prices(returns))},
        timeframe="M5", now=NOW,
    )
    assert result["status"] == "blocked_invalid_market_data"


def test_empty_positions_block():
    instruments, quotes = market()
    result = PortfolioHistoricalStress.analyze(
        snapshot([]), instruments, quotes, {}, timeframe="M5", now=NOW,
    )
    assert result["status"] == "blocked_no_open_positions"


def test_same_symbol_multiple_positions_are_aggregated_in_scenario():
    returns = [-0.001 * (1 + .2 * sin(i * .2)) for i in range(130)]
    instruments, quotes = market()
    positions = [
        {"symbol": "EURUSDm", "side": "buy", "volume": .1, "entry_price": 1.1},
        {"symbol": "EURUSDm", "side": "sell", "volume": .05, "entry_price": 1.1},
    ]
    result = PortfolioHistoricalStress.analyze(
        snapshot(positions), instruments, quotes,
        {"EURUSDm": candle(prices(returns))},
        timeframe="M5", now=NOW,
    )
    assert result["status"] == "calculated_historical_diagnostic_only"
    assert result["symbols"] == ["EURUSDm"]
    assert result["scenario_count"] == 130


def test_future_candle_timestamp_blocks():
    returns = [0.001 * sin(i * .3) for i in range(130)]
    instruments, quotes = market()
    eur = candle(prices(returns))
    eur["bars"][-1]["time_unix"] = int(NOW.timestamp()) + INTERVAL
    result = PortfolioHistoricalStress.analyze(
        snapshot(POSITIONS), instruments, quotes,
        {"EURUSDm": eur, "GBPUSDm": candle(prices(returns))},
        timeframe="M5", now=NOW,
    )
    assert result["status"] == "blocked_invalid_market_data"
    assert any("future_candle_timestamp" in item for item in result["blocking_reasons"])


def test_stale_candle_capture_blocks():
    from datetime import timedelta
    returns = [0.001 * sin(i * .3) for i in range(130)]
    instruments, quotes = market()
    result = PortfolioHistoricalStress.analyze(
        snapshot(POSITIONS), instruments, quotes,
        {"EURUSDm": candle(prices(returns), captured=NOW - timedelta(days=1)),
         "GBPUSDm": candle(prices(returns))},
        timeframe="M5", now=NOW,
    )
    assert result["status"] == "blocked_invalid_market_data"
    assert any("stale_or_future_candle_capture" in item for item in result["blocking_reasons"])
