from datetime import datetime, timezone
from math import exp, sin, cos

from services.portfolio_intelligence import PortfolioIntelligence


NOW = datetime.now(timezone.utc)
INTERVAL = 300
START = int(NOW.timestamp()) - 150 * INTERVAL


def make_market():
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
    positions = [
        {"symbol": "EURUSDm", "side": "buy", "volume": .1, "entry_price": 1.10},
        {"symbol": "GBPUSDm", "side": "buy", "volume": .1, "entry_price": 1.25},
    ]
    returns = [0.001 * sin(i * .31) + .0002 * cos(i * .17) for i in range(130)]
    closes = [1.0]
    for value in returns:
        closes.append(closes[-1] * exp(value))
    candles = {}
    for symbol in ("EURUSDm", "GBPUSDm"):
        candles[symbol] = {
            "timeframe": "M5", "interval_seconds": INTERVAL,
            "bars": [{"time_unix": START + i * INTERVAL, "close": price}
                     for i, price in enumerate(closes)],
            "source": "metatrader5_local_terminal",
            "closed_candles_only": True, "data_quality": "valid",
            "validation_errors": [], "captured_at": NOW.isoformat(),
        }
    snapshot = {
        "account": {"equity": 10000.0, "currency": "USD"},
        "positions": positions,
        "position_risk_complete": True,
        "open_risk_fraction": .01,
        "open_risk_amount": 100.0,
        "portfolio_evidence_verified": False,
    }
    return snapshot, instruments, quotes, candles


def test_unified_market_risk_exposes_all_diagnostic_layers():
    snapshot, instruments, quotes, candles = make_market()
    result = PortfolioIntelligence.analyze_with_market_risk(
        snapshot, instruments, quotes, candles,
        timeframe="M5", min_correlation_samples=100,
        correlation_window=120, min_stress_scenarios=100,
    )
    assert result["statistical_correlation"]["status"] == "calculated_diagnostic_only"
    assert result["historical_stress"]["status"] == "calculated_historical_diagnostic_only"
    assert result["market_risk_diagnostics"]["status"] == "complete_diagnostic_only"
    assert result["market_risk_diagnostics"]["components"]["gross_currency_concentration"] is True
    assert result["approval_ready"] is False
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0


def test_unified_market_risk_fails_closed_when_correlation_history_is_missing():
    snapshot, instruments, quotes, candles = make_market()
    candles.pop("GBPUSDm")
    result = PortfolioIntelligence.analyze_with_market_risk(
        snapshot, instruments, quotes, candles,
        timeframe="M5", min_correlation_samples=100,
        correlation_window=120, min_stress_scenarios=100,
    )
    assert result["statistical_correlation"]["status"] == "blocked_insufficient_or_invalid_inputs"
    assert result["historical_stress"]["status"] == "blocked_invalid_market_data"
    assert result["market_risk_diagnostics"]["status"] == "partially_available_or_blocked"
    assert result["approval_ready"] is False
    assert result["live_execution_enabled"] is False
