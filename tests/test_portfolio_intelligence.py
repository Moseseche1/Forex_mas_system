import pytest
from services.portfolio_intelligence import PortfolioIntelligence


def snap(positions,**kw):
    d={"account":{"equity":10000,"currency":"USD"},"positions":positions,"position_risk_complete":True,
       "open_risk_fraction":.01,"open_risk_amount":100,"portfolio_evidence_verified":False}; d.update(kw); return d


def specs():
    return {"EURUSDm":{"currency_base":"EUR","currency_profit":"USD","trade_contract_size":100000,"research_eligible":True},
            "GBPUSDm":{"currency_base":"GBP","currency_profit":"USD","trade_contract_size":100000,"research_eligible":True}}


def test_native_long_legs():
    r=PortfolioIntelligence.analyze(snap([{"symbol":"EURUSDm","side":"buy","volume":.1,"entry_price":1.1}]),specs())
    assert {x["currency"]:x["net_units"] for x in r["currency_exposure"]}=={"EUR":10000,"USD":-11000}
    assert not r["approval_ready"]


def test_short_reverses_legs():
    r=PortfolioIntelligence.analyze(snap([{"symbol":"EURUSDm","side":"sell","volume":.2,"entry_price":1.25}]),specs())
    assert {x["currency"]:x["net_units"] for x in r["currency_exposure"]}=={"EUR":-20000,"USD":25000}


def test_overlap_uses_original_indices_after_invalid_position():
    ps=[{"symbol":"MISSING"},{"symbol":"EURUSDm","side":"buy","volume":.1,"entry_price":1.1},
        {"symbol":"GBPUSDm","side":"sell","volume":.1,"entry_price":1.3}]
    r=PortfolioIntelligence.analyze(snap(ps),specs())
    assert r["shared_currency_pairs"]==[{"position_indices":[1,2],"shared_currencies":["USD"]}]


def test_missing_metadata_marks_incomplete():
    r=PortfolioIntelligence.analyze(snap([{"symbol":"EURUSDm","side":"buy","volume":.1,"entry_price":1.1}]),{})
    assert not r["exposure_complete"]


def test_incomplete_risk_blocks():
    r=PortfolioIntelligence.analyze(snap([],position_risk_complete=False,open_risk_fraction=None,open_risk_amount=None),specs())
    assert r["risk_status"]=="blocked_incomplete_position_risk"


def test_over_three_percent_blocks():
    r=PortfolioIntelligence.analyze(snap([],open_risk_fraction=.031,open_risk_amount=310),specs())
    assert r["risk_status"]=="blocked_aggregate_risk_cap_exceeded"


def test_provenance_unverified_blocks():
    r=PortfolioIntelligence.analyze(snap([]),specs())
    assert not r["approval_ready"] and not r["portfolio_evidence_verified"]


def test_invalid_cap_rejected():
    with pytest.raises(ValueError): PortfolioIntelligence.analyze(snap([]),specs(),max_open_risk_fraction=.04)


def market_quotes():
    return {
        "EURUSDm": {"bid": 1.10, "ask": 1.11, "quote_age_seconds": 1,
                    "is_fresh": True, "source": "metatrader5_local_terminal"},
        "GBPUSDm": {"bid": 1.25, "ask": 1.26, "quote_age_seconds": 1,
                    "is_fresh": True, "source": "metatrader5_local_terminal"},
    }


def test_portfolio_workflow_attaches_account_currency_conversion():
    positions = [{"symbol": "EURUSDm", "side": "buy", "volume": 0.1, "entry_price": 1.1}]
    result = PortfolioIntelligence.analyze_with_conversion(snap(positions), specs(), market_quotes())
    conversion = result["currency_conversion"]
    assert conversion["conversion_complete"] is True
    assert conversion["account_currency"] == "USD"
    assert conversion["status"] == "complete_diagnostic_only"
    assert result["approval_ready"] is False
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0


def test_incomplete_native_exposure_prevents_conversion():
    positions = [{"symbol": "MISSING", "side": "buy", "volume": 0.1, "entry_price": 1.1}]
    result = PortfolioIntelligence.analyze_with_conversion(snap(positions), specs(), market_quotes())
    assert result["currency_conversion"]["conversion_complete"] is False
    assert result["currency_conversion"]["status"] == "blocked_incomplete_native_exposure"
    assert result["approval_ready"] is False


def test_missing_conversion_quote_blocks_account_currency_total():
    positions = [{"symbol": "EURUSDm", "side": "buy", "volume": 0.1, "entry_price": 1.1}]
    quotes = market_quotes()
    quotes["EURUSDm"]["is_fresh"] = False
    result = PortfolioIntelligence.analyze_with_conversion(snap(positions), specs(), quotes)
    assert result["currency_conversion"]["conversion_complete"] is False
    assert result["currency_conversion"]["net_account_currency_amount"] is None
    assert result["approval_ready"] is False


def test_conversion_api_rejects_non_dictionary_quotes():
    with pytest.raises(ValueError):
        PortfolioIntelligence.analyze_with_conversion(snap([]), specs(), [])


def test_missing_account_currency_blocks_conversion_without_exception():
    data = snap([{"symbol": "EURUSDm", "side": "buy", "volume": 0.1, "entry_price": 1.1}])
    data["account"]["currency"] = None
    result = PortfolioIntelligence.analyze_with_conversion(data, specs(), market_quotes())
    assert result["currency_conversion"]["status"] == "blocked_account_currency_unavailable"
    assert result["currency_conversion"]["conversion_complete"] is False
    assert result["approval_ready"] is False


def test_gross_exposure_preserves_offsetting_positions_before_netting():
    positions = [
        {"symbol": "EURUSDm", "side": "buy", "volume": 0.1, "entry_price": 1.1},
        {"symbol": "EURUSDm", "side": "sell", "volume": 0.1, "entry_price": 1.1},
    ]
    result = PortfolioIntelligence.analyze(snap(positions), specs())
    net = {row["currency"]: row["net_units"] for row in result["currency_exposure"]}
    gross = {row["currency"]: row["gross_units"] for row in result["currency_exposure"]}
    assert net == {"EUR": 0.0, "USD": 0.0}
    assert gross == {"EUR": 20000.0, "USD": 22000.0}


def test_currency_concentration_uses_gross_exposure_not_netted_exposure():
    positions = [
        {"symbol": "EURUSDm", "side": "buy", "volume": 0.1, "entry_price": 1.1},
        {"symbol": "EURUSDm", "side": "sell", "volume": 0.1, "entry_price": 1.1},
    ]
    result = PortfolioIntelligence.analyze_with_concentration(snap(positions), specs(), market_quotes())
    concentration = result["currency_concentration"]
    assert concentration["concentration_complete"] is True
    assert concentration["status"] == "calculated_diagnostic_only"
    assert concentration["gross_converted_exposure"] == pytest.approx(44000.0)
    assert concentration["hhi"] == pytest.approx(0.5)
    assert concentration["effective_currency_count"] == pytest.approx(2.0)
    assert result["approval_ready"] is False
    assert result["live_execution_enabled"] is False


def test_missing_quote_blocks_gross_currency_concentration():
    positions = [{"symbol": "EURUSDm", "side": "buy", "volume": 0.1, "entry_price": 1.1}]
    quotes = market_quotes()
    quotes["EURUSDm"]["is_fresh"] = False
    result = PortfolioIntelligence.analyze_with_concentration(snap(positions), specs(), quotes)
    assert result["currency_concentration"]["concentration_complete"] is False
    assert result["currency_concentration"]["status"] == "blocked_incomplete_gross_conversion"
    assert result["currency_concentration"]["hhi"] is None


def test_empty_portfolio_reports_no_open_fx_exposure():
    result = PortfolioIntelligence.analyze_with_concentration(snap([]), specs(), market_quotes())
    assert result["currency_concentration"]["status"] == "no_open_fx_exposure"
    assert result["currency_concentration"]["concentration_complete"] is True
    assert result["currency_concentration"]["hhi"] is None


def test_incomplete_native_positions_block_concentration():
    result = PortfolioIntelligence.analyze_with_concentration(
        snap([{"symbol": "MISSING"}]), specs(), market_quotes())
    assert result["currency_concentration"]["status"] == "blocked_incomplete_native_exposure"
    assert result["currency_concentration"]["concentration_complete"] is False
