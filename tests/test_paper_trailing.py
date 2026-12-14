import pytest

from paper.trailing import trailing_levels


def make_order(side="long", stop=99.0, target=104.0):
    return {
        "side": side,
        "entry_price": 100.0,
        "stop_price": stop,
        "target_price": target,
        "tick_size": 0.01,
    }


def test_long_trailing_stop_activates_after_favorable_excursion_and_never_loosens():
    order = make_order()
    state = {"peak_price": 100.0, "trough_price": 100.0}
    inactive = trailing_levels(order, state, mark=100.5, atr=0.5)
    assert inactive["trailing_active"] is False
    assert inactive["stop_price"] == 99.0

    active = trailing_levels(order, state, mark=101.0, atr=0.5)
    assert active["trailing_active"] is True
    assert active["stop_price"] > 99.0

    order["stop_price"] = active["stop_price"]
    next_state = {"peak_price": active["peak_price"], "trough_price": active["trough_price"]}
    pullback = trailing_levels(order, next_state, mark=100.8, atr=0.5)
    assert pullback["stop_price"] >= active["stop_price"]


def test_short_trailing_stop_activates_and_never_moves_up():
    order = make_order("short", stop=101.0, target=96.0)
    state = {"peak_price": 100.0, "trough_price": 100.0}
    active = trailing_levels(order, state, mark=99.0, atr=0.5)
    assert active["trailing_active"] is True
    assert active["stop_price"] < 101.0

    order["stop_price"] = active["stop_price"]
    next_state = {"peak_price": active["peak_price"], "trough_price": active["trough_price"]}
    pullback = trailing_levels(order, next_state, mark=99.2, atr=0.5)
    assert pullback["stop_price"] <= active["stop_price"]


def test_intrabar_stop_trigger_is_detected():
    order = make_order(stop=99.0)
    state = {"peak_price": 100.0, "trough_price": 100.0}
    result = trailing_levels(order, state, mark=98.9, atr=0.5)
    assert result["stop_triggered"] is True


def test_invalid_risk_distance_is_rejected():
    order = make_order(stop=100.0)
    with pytest.raises(ValueError, match="initial risk"):
        trailing_levels(order, {"peak_price": 100.0, "trough_price": 100.0}, 101.0, 0.5)
