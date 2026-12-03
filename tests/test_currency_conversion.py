import pytest
from services.currency_conversion import CurrencyConversionGraph


def market():
    specs={"EURUSDm":{"currency_base":"EUR","currency_profit":"USD","research_eligible":True},
           "GBPUSDm":{"currency_base":"GBP","currency_profit":"USD","research_eligible":True}}
    quotes={"EURUSDm":{"bid":1.10,"ask":1.11,"quote_age_seconds":1,"is_fresh":True,"source":"metatrader5_local_terminal"},
            "GBPUSDm":{"bid":1.25,"ask":1.26,"quote_age_seconds":1,"is_fresh":True,"source":"metatrader5_local_terminal"}}
    return specs,quotes


def test_positive_asset_uses_bid():
    s,q=market(); r=CurrencyConversionGraph().convert([{"currency":"EUR","net_units":100}],"USD",s,q)
    assert r["conversions"][0]["converted_account_amount"]==pytest.approx(110)
    assert r["conversions"][0]["path"][0]["price_side"]=="bid"


def test_negative_liability_uses_ask():
    s,q=market(); r=CurrencyConversionGraph().convert([{"currency":"EUR","net_units":-100}],"USD",s,q)
    assert r["conversions"][0]["converted_account_amount"]==pytest.approx(-111)
    assert r["conversions"][0]["path"][0]["price_side"]=="ask"


def test_inverse_asset_uses_inverse_ask():
    s,q=market(); r=CurrencyConversionGraph().convert([{"currency":"USD","net_units":111}],"EUR",s,q)
    assert r["conversions"][0]["converted_account_amount"]==pytest.approx(100)
    assert r["conversions"][0]["path"][0]["price_side"]=="inverse_ask"


def test_stale_quote_blocks_and_suppresses_aggregate():
    s,q=market(); q["EURUSDm"]["is_fresh"]=False
    r=CurrencyConversionGraph().convert([{"currency":"EUR","net_units":100}],"USD",s,q)
    assert not r["conversion_complete"] and r["net_account_currency_amount"] is None


def test_ambiguous_shortest_paths_blocked():
    s={"EURGBPm":{"currency_base":"EUR","currency_profit":"GBP","research_eligible":True},
       "GBPUSDm":{"currency_base":"GBP","currency_profit":"USD","research_eligible":True},
       "EURJPYm":{"currency_base":"EUR","currency_profit":"JPY","research_eligible":True},
       "JPYUSDm":{"currency_base":"JPY","currency_profit":"USD","research_eligible":True}}
    q={k:{"bid":1.0,"ask":1.01,"quote_age_seconds":1,"is_fresh":True,"source":"metatrader5_local_terminal"} for k in s}
    r=CurrencyConversionGraph(max_hops=2).convert([{"currency":"EUR","net_units":10}],"USD",s,q)
    assert not r["conversion_complete"]
    assert "EUR:ambiguous_shortest_conversion_path" in r["blocking_reasons"]


def test_non_native_quote_rejected():
    s,q=market(); q["EURUSDm"]["source"]="oanda"
    r=CurrencyConversionGraph().convert([{"currency":"EUR","net_units":10}],"USD",s,q)
    assert not r["conversion_complete"]


def test_identity_conversion_needs_no_quote():
    r=CurrencyConversionGraph().convert([{"currency":"USD","net_units":25}],"USD",{}, {})
    assert r["conversion_complete"] and r["net_account_currency_amount"]==25


def test_invalid_hop_limit():
    with pytest.raises(ValueError): CurrencyConversionGraph(max_hops=0)
