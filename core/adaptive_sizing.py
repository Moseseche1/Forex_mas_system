"""Conservative adaptive position sizing for research and paper evaluation.

This layer can only reduce the configured per-trade risk budget. It never
increases risk above the base limit and never uses prior losses/profits to
escalate size. It does not submit or manage broker orders.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from core.risk import SizingResult, size_position


@dataclass(frozen=True)
class AdaptiveSizingResult:
    approved: bool
    sizing: SizingResult | None
    effective_risk_fraction: float
    confidence_factor: float
    volatility_factor: float
    remaining_open_risk_fraction: float
    reason: str


def _finite_number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def calculate_adaptive_position(
    *,
    equity: float,
    base_risk_fraction: float,
    confidence_score: float,
    minimum_confidence: float,
    observed_volatility_ratio: float,
    target_volatility_ratio: float,
    open_risk_fraction: float,
    max_open_risk_fraction: float,
    entry_price: float,
    stop_price: float,
    tick_size: float,
    tick_value_per_lot: float,
    volume_min: float,
    volume_max: float,
    volume_step: float,
    estimated_cost_per_lot: float = 0.0,
) -> AdaptiveSizingResult:
    """Calculate a risk-capped lot size using confidence, volatility and exposure.

    Volatility ratios are expressed relative to a strategy's calibrated target:
    1.0 means at target, 1.5 means 50% above target. Low volatility does not
    increase risk; the volatility factor is capped at 1.0.

    Confidence below the configured threshold blocks the trade. At or above
    the threshold, confidence scales the base budget down (never up).
    """
    vals = {
        "equity": equity,
        "base_risk_fraction": base_risk_fraction,
        "confidence_score": confidence_score,
        "minimum_confidence": minimum_confidence,
        "observed_volatility_ratio": observed_volatility_ratio,
        "target_volatility_ratio": target_volatility_ratio,
        "open_risk_fraction": open_risk_fraction,
        "max_open_risk_fraction": max_open_risk_fraction,
    }
    v = {key: _finite_number(key, value) for key, value in vals.items()}

    if v["equity"] <= 0:
        raise ValueError("equity must be positive")
    if not 0 < v["base_risk_fraction"] <= 0.01:
        raise ValueError("base_risk_fraction must be in (0, 1%]")
    if not 0 <= v["confidence_score"] <= 1:
        raise ValueError("confidence_score must be between 0 and 1")
    if not 0 < v["minimum_confidence"] <= 1:
        raise ValueError("minimum_confidence must be in (0, 1]")
    if v["observed_volatility_ratio"] <= 0 or v["target_volatility_ratio"] <= 0:
        raise ValueError("volatility ratios must be positive")
    if not 0 <= v["open_risk_fraction"] <= 0.03:
        raise ValueError("open_risk_fraction must be between 0 and 3%")
    if not 0 < v["max_open_risk_fraction"] <= 0.03:
        raise ValueError("max_open_risk_fraction must be in (0, 3%]")
    if v["open_risk_fraction"] > v["max_open_risk_fraction"]:
        return AdaptiveSizingResult(
            False, None, 0.0, 0.0, 0.0, 0.0,
            "Existing portfolio risk already exceeds the configured cap",
        )
    if v["confidence_score"] < v["minimum_confidence"]:
        return AdaptiveSizingResult(
            False, None, 0.0, 0.0, 0.0,
            v["max_open_risk_fraction"] - v["open_risk_fraction"],
            "Signal confidence is below the minimum research threshold",
        )

    confidence_factor = v["confidence_score"]
    volatility_factor = min(
        1.0,
        v["target_volatility_ratio"] / v["observed_volatility_ratio"],
    )
    remaining = v["max_open_risk_fraction"] - v["open_risk_fraction"]
    effective_risk = min(
        v["base_risk_fraction"] * confidence_factor * volatility_factor,
        remaining,
        v["base_risk_fraction"],
    )
    if effective_risk <= 0:
        return AdaptiveSizingResult(
            False, None, 0.0, confidence_factor, volatility_factor, remaining,
            "No portfolio risk capacity remains",
        )

    sized = size_position(
        equity=v["equity"],
        risk_fraction=effective_risk,
        entry_price=entry_price,
        stop_price=stop_price,
        tick_size=tick_size,
        tick_value_per_lot=tick_value_per_lot,
        volume_min=volume_min,
        volume_max=volume_max,
        volume_step=volume_step,
        estimated_cost_per_lot=estimated_cost_per_lot,
    )
    return AdaptiveSizingResult(
        sized.approved,
        sized,
        effective_risk if sized.approved else 0.0,
        confidence_factor,
        volatility_factor,
        remaining,
        sized.reason,
    )
