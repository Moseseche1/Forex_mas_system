import copy

import pytest

from config.operating_profile import (
    MAJOR_PAIRS,
    OperatingProfileError,
    load_operating_profile,
    validate_operating_profile,
)


def test_checked_in_profile_loads_and_is_research_only():
    profile = load_operating_profile()
    assert set(profile["canonical_symbols"]) == MAJOR_PAIRS
    assert profile["execution"]["current_mode"] == "research_and_paper_only"
    assert profile["execution"]["live_order_submission_enabled"] is False


def test_empty_exact_symbol_mapping_is_allowed_before_local_terminal_validation():
    profile = load_operating_profile()
    assert profile["broker"]["symbol_mapping"] == {}
    validate_operating_profile(profile, require_symbol_mappings=False)
    with pytest.raises(OperatingProfileError, match="mappings are still missing"):
        validate_operating_profile(profile, require_symbol_mappings=True)


def test_non_major_pair_is_rejected():
    profile = load_operating_profile()
    profile["canonical_symbols"] = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "EURGBP"]
    with pytest.raises(OperatingProfileError, match="seven unique major"):
        validate_operating_profile(profile)


def test_duplicate_broker_mapping_is_rejected():
    profile = load_operating_profile()
    profile["broker"]["symbol_mapping"] = {"EURUSD": "EURUSDm", "GBPUSD": "EURUSDm"}
    with pytest.raises(OperatingProfileError, match="must be unique"):
        validate_operating_profile(profile)


def test_suffix_inference_cannot_be_enabled():
    profile = load_operating_profile()
    profile["broker"]["suffix_inference_allowed"] = True
    with pytest.raises(OperatingProfileError, match="suffix inference"):
        validate_operating_profile(profile)


def test_risk_ceiling_cannot_exceed_one_percent():
    profile = load_operating_profile()
    profile["risk_policy"]["per_trade_risk_ceiling_fraction"] = 0.0101
    with pytest.raises(OperatingProfileError, match="no more than 1%"):
        validate_operating_profile(profile)


@pytest.mark.parametrize("flag", [
    "demo_order_submission_enabled",
    "live_order_submission_enabled",
    "live_execution_implemented",
])
def test_all_broker_order_execution_flags_must_remain_disabled(flag):
    profile = load_operating_profile()
    profile["execution"][flag] = True
    with pytest.raises(OperatingProfileError, match=flag):
        validate_operating_profile(profile)


def test_agents_cannot_change_risk_or_override_execution():
    profile = load_operating_profile()
    profile["risk_policy"]["agent_risk_policy_mutation_allowed"] = True
    with pytest.raises(OperatingProfileError, match="mutate risk"):
        validate_operating_profile(profile)
    profile = load_operating_profile()
    profile["strategy_router"]["ai_can_select_or_override_live_orders"] = True
    with pytest.raises(OperatingProfileError, match="advisory"):
        validate_operating_profile(profile)
