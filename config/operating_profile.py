"""Load and validate the selected Olympus FX operating profile.

This module validates research configuration only. It does not connect to a
broker or authorize demo/live execution.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROFILE_PATH = Path(__file__).with_name("olympus_fx_operating_profile.json")
MAJOR_PAIRS = frozenset({
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD"
})
ALLOWED_STRATEGIES = frozenset({
    "trend_continuation",
    "range_mean_reversion",
    "confirmed_volatility_breakout",
})


class OperatingProfileError(ValueError):
    """Raised when the operating profile violates a hard policy."""


def load_operating_profile(path: str | Path = PROFILE_PATH) -> dict[str, Any]:
    """Load JSON profile and validate its structural and safety invariants."""
    try:
        profile = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OperatingProfileError(f"Unable to load operating profile: {exc}") from exc
    validate_operating_profile(profile)
    return profile


def validate_operating_profile(
    profile: dict[str, Any], *, require_symbol_mappings: bool = False
) -> None:
    """Validate selected market universe, routing policy and execution boundary."""
    if not isinstance(profile, dict):
        raise OperatingProfileError("Profile must be a JSON object")

    if profile.get("trading_style") != "hybrid":
        raise OperatingProfileError("Only the selected hybrid trading style is allowed")
    if profile.get("market_scope") != "major_forex_pairs_only":
        raise OperatingProfileError("Market scope must remain major Forex pairs only")

    symbols = profile.get("canonical_symbols")
    if not isinstance(symbols, list) or len(symbols) != len(MAJOR_PAIRS):
        raise OperatingProfileError("Canonical symbol list must contain exactly seven major pairs")
    if len(set(symbols)) != len(symbols) or set(symbols) != MAJOR_PAIRS:
        raise OperatingProfileError("Canonical symbols must be the seven unique major USD pairs")

    broker = profile.get("broker", {})
    if broker.get("name") != "Exness" or broker.get("platform") != "MetaTrader 5":
        raise OperatingProfileError("Broker target must remain Exness MetaTrader 5")
    if broker.get("symbol_mapping_policy") != "exact_match_only":
        raise OperatingProfileError("Broker symbol mapping must use exact matches only")
    if broker.get("suffix_inference_allowed") is not False:
        raise OperatingProfileError("Broker symbol suffix inference must remain disabled")

    mapping = broker.get("symbol_mapping")
    if not isinstance(mapping, dict):
        raise OperatingProfileError("Broker symbol mapping must be an object")
    if not set(mapping).issubset(MAJOR_PAIRS):
        raise OperatingProfileError("Broker mapping contains a non-major currency pair")
    if any(not isinstance(value, str) or not value.strip() for value in mapping.values()):
        raise OperatingProfileError("Every configured broker symbol mapping must be a non-empty exact symbol")
    if len(set(mapping.values())) != len(mapping):
        raise OperatingProfileError("Broker symbol mappings must be unique")
    if require_symbol_mappings and set(mapping) != MAJOR_PAIRS:
        missing = sorted(MAJOR_PAIRS - set(mapping))
        raise OperatingProfileError(f"Exact Exness symbol mappings are still missing: {', '.join(missing)}")

    router = profile.get("strategy_router", {})
    if set(router.get("candidate_strategies", [])) != ALLOWED_STRATEGIES:
        raise OperatingProfileError("Hybrid router must retain the three approved research specialists")
    if router.get("fallback") != "no_trade" or router.get("require_closed_candles") is not True:
        raise OperatingProfileError("Router must fail closed to no-trade and use completed candles")
    if router.get("ai_role") != "advisory_only" or router.get("ai_can_select_or_override_live_orders") is not False:
        raise OperatingProfileError("AI outputs must remain advisory and cannot override execution controls")

    risk = profile.get("risk_policy", {})
    ceiling = risk.get("per_trade_risk_ceiling_fraction")
    if not isinstance(ceiling, (int, float)) or isinstance(ceiling, bool) or not 0 < ceiling <= 0.01:
        raise OperatingProfileError("Per-trade risk ceiling must be positive and no more than 1%")
    if risk.get("inherit_stricter_existing_limits") is not True:
        raise OperatingProfileError("Stricter existing risk controls must remain in force")
    if risk.get("agent_risk_policy_mutation_allowed") is not False:
        raise OperatingProfileError("Agents must not be able to mutate risk policy")

    execution = profile.get("execution", {})
    if execution.get("roadmap_choice") != "live_later":
        raise OperatingProfileError("Execution roadmap must remain live_later")
    if execution.get("current_mode") != "research_and_paper_only":
        raise OperatingProfileError("Current execution mode must remain research and paper only")
    if execution.get("market_data_mode") != "read_only":
        raise OperatingProfileError("Market data must remain read-only")
    for flag in ("demo_order_submission_enabled", "live_order_submission_enabled", "live_execution_implemented"):
        if execution.get(flag) is not False:
            raise OperatingProfileError(f"{flag} must remain false")

    safety = profile.get("operational_safety", {})
    for flag in (
        "fail_closed_on_stale_or_incomplete_data",
        "fail_closed_on_unknown_symbol_metadata",
        "fail_closed_on_missing_stop_loss",
        "fail_closed_on_incomplete_portfolio_diagnostics",
        "credentials_in_repository_allowed",
    ):
        expected = False if flag == "credentials_in_repository_allowed" else True
        if safety.get(flag) is not expected:
            raise OperatingProfileError(f"Operational safety invariant failed: {flag}")
