import pytest

from services.portfolio_intelligence import PortfolioIntelligence


def snapshot(positions=None, **overrides):
    data = {
        "account": {"equity": 10000, "currency": "USD"},
        "positions": positions or [],
        "position_risk_complete": True,
        "open_risk_fraction": 0.01,
        "open_risk_amount": 100,
        "portfolio_evidence_verified": False,
    }
    data.update(overrides)
    return data


def instruments():
    return {
        "EURUSDm": {
            "currency_base": "EUR", "currency_profit": "USD",
            "trade_contract_size": 100000,
        },
        "GBPUSDm": {
            "currency_base": "GBP", "currency_profit": "USD",
            "trade_contract_size": 100000,
        },
    }


def test_long_fx_position_reports_native_currency_legs():
    result = PortfolioIntelligence.analyze(
        snapshot([{"symbol": "EURUSDm", "side": "buy", "volume": 0.1, "entry_price": 1.1}]),
        instruments(),
    )
    exposure = {item["currency"]: item["net_units"] for item in result["currency_exposure"]}
    assert exposure == {"EUR": 10000, "USD": -11000}
    assert result["approval_ready"] is False
    assert "portfolio_provenance_not_verified" in result["blocking_reasons"]


def test_short_position_reverses_currency_legs():
    result = PortfolioIntelligence.analyze(
        snapshot([{"symbol": "EURUSDm", "side": "sell", "volume": 0.2, "entry_price": 1.25}]),
        instruments(),
    )
    exposure = {item["currency"]: item["net_units"] for item in result["currency_exposure"]}
    assert exposure == {"EUR": -20000, "USD": 25000}


def test_shared_currency_overlap_is_detected():
    result = PortfolioIntelligence.analyze(snapshot([
        {"symbol": "EURUSDm", "side": "buy", "volume": 0.1, "entry_price": 1.1},
        {"symbol": "GBPUSDm", "side": "sell", "volume": 0.1, "entry_price": 1.3},
    ]), instruments())
    assert result["shared_currency_pairs"] == [
        {"position_indices": [0, 1], "shared_currencies": ["USD"]}
    ]


def test_missing_instrument_metadata_marks_exposure_incomplete():
    result = PortfolioIntelligence.analyze(
        snapshot([{"symbol": "EURUSDm", "side": "buy", "volume": 0.1, "entry_price": 1.1}]),
        {},
    )
    assert result["exposure_complete"] is False
    assert "position_0_instrument_metadata_missing" in result["blocking_reasons"]


def test_missing_stop_risk_blocks_account_risk_assessment():
    result = PortfolioIntelligence.analyze(
        snapshot(position_risk_complete=False, open_risk_fraction=None, open_risk_amount=None),
        instruments(),
    )
    assert result["risk_status"] == "blocked_incomplete_position_risk"
    assert result["approval_ready"] is False


def test_aggregate_risk_above_three_percent_is_blocked():
    result = PortfolioIntelligence.analyze(
        snapshot(open_risk_fraction=0.031, open_risk_amount=310),
        instruments(),
    )
    assert result["risk_status"] == "blocked_aggregate_risk_cap_exceeded"
    assert result["approval_ready"] is False


def test_unverified_provenance_never_becomes_approval_ready():
    result = PortfolioIntelligence.analyze(snapshot(), instruments())
    assert result["approval_ready"] is False
    assert result["portfolio_evidence_verified"] is False


def test_invalid_risk_cap_rejected():
    with pytest.raises(ValueError):
        PortfolioIntelligence.analyze(snapshot(), instruments(), max_open_risk_fraction=0.04)
