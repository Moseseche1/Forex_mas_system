import pytest
from services.portfolio_intelligence import PortfolioIntelligence


def snap(positions,**kw):
    d={"account":{"equity":10000,"currency":"USD"},"positions":positions,"position_risk_complete":True,
       "open_risk_fraction":.01,"open_risk_amount":100,"portfolio_evidence_verified":False}; d.update(kw); return d


def specs():
    return {"EURUSDm":{"currency_base":"EUR","currency_profit":"USD","trade_contract_size":100000},
            "GBPUSDm":{"currency_base":"GBP","currency_profit":"USD","trade_contract_size":100000}}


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
