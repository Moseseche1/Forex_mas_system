import pytest

from core.adaptive_sizing import calculate_adaptive_position


def inputs(**overrides):
    values = dict(
        equity=10_000,
        base_risk_fraction=0.01,
        confidence_score=0.9,
        minimum_confidence=0.65,
        observed_volatility_ratio=1.0,
        target_volatility_ratio=1.0,
        open_risk_fraction=0.0,
        max_open_risk_fraction=0.03,
        entry_price=1.1000,
        stop_price=1.0990,
        tick_size=0.0001,
        tick_value_per_lot=10,
        volume_min=0.01,
        volume_max=100,
        volume_step=0.01,
        estimated_cost_per_lot=0.0,
    )
    values.update(overrides)
    return values


def test_adaptive_sizing_is_bounded_by_base_risk_and_one_percent():
    result = calculate_adaptive_position(**inputs())
    assert result.approved
    assert result.effective_risk_fraction <= 0.01
    assert result.sizing.estimated_loss <= result.sizing.risk_budget
    assert result.sizing.risk_budget <= 100


def test_low_confidence_blocks_trade():
    result = calculate_adaptive_position(**inputs(confidence_score=0.5))
    assert not result.approved
    assert result.sizing is None
    assert result.effective_risk_fraction == 0


def test_high_volatility_reduces_risk_budget():
    normal = calculate_adaptive_position(**inputs())
    volatile = calculate_adaptive_position(
        **inputs(observed_volatility_ratio=2.0)
    )
    assert volatile.approved
    assert volatile.volatility_factor == pytest.approx(0.5)
    assert volatile.effective_risk_fraction < normal.effective_risk_fraction
    assert volatile.sizing.volume_lots <= normal.sizing.volume_lots


def test_low_volatility_never_increases_risk_above_base():
    result = calculate_adaptive_position(
        **inputs(observed_volatility_ratio=0.5)
    )
    assert result.approved
    assert result.volatility_factor == 1.0
    assert result.effective_risk_fraction <= 0.01


def test_existing_open_risk_caps_new_trade_budget():
    result = calculate_adaptive_position(
        **inputs(open_risk_fraction=0.029, max_open_risk_fraction=0.03)
    )
    assert result.approved
    assert result.effective_risk_fraction <= 0.001
    assert result.sizing.risk_budget <= 10


def test_existing_open_risk_over_cap_fails_closed():
    result = calculate_adaptive_position(
        **inputs(open_risk_fraction=0.031, max_open_risk_fraction=0.03)
    )
    assert not result.approved
    assert result.sizing is None


def test_confidence_or_volatility_cannot_raise_risk_above_base():
    result = calculate_adaptive_position(
        **inputs(confidence_score=1.0, observed_volatility_ratio=0.1)
    )
    assert result.approved
    assert result.effective_risk_fraction <= 0.01


@pytest.mark.parametrize(
    "field,value",
    [
        ("equity", float("nan")),
        ("confidence_score", 1.1),
        ("observed_volatility_ratio", 0),
        ("base_risk_fraction", 0.02),
        ("open_risk_fraction", -0.01),
    ],
)
def test_invalid_inputs_are_rejected(field, value):
    with pytest.raises(ValueError):
        calculate_adaptive_position(**inputs(**{field: value}))
