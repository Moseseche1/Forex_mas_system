"""Conservative OHLC candle exit evaluation for paper positions."""
from math import isfinite


def evaluate_candle_exit(order: dict, candle: dict) -> dict | None:
    """Return a deterministic exit; stop wins if stop and target are both touched.

    Stop gaps fill at the candle open when that is worse than the stop.
    Target gaps receive no price improvement (filled at the target).
    """
    try:
        o, h, l, c = (float(candle[k]) for k in ("open", "high", "low", "close"))
        stop = float(order["stop_price"])
        target = float(order["target_price"])
        side = order["side"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Candle and order require valid OHLC and price levels") from exc

    if not all(isfinite(x) and x > 0 for x in (o, h, l, c, stop, target)):
        raise ValueError("Candle and order prices must be finite and positive")
    if h < max(o, c) or l > min(o, c) or h < l:
        raise ValueError("Invalid OHLC candle")
    if side not in ("long", "short"):
        raise ValueError("side must be long or short")

    if side == "long":
        stop_hit, target_hit = l <= stop, h >= target
        if stop_hit:
            return {"exit_price": min(o, stop), "reason": "stop_loss",
                    "assumption": "stop_first_if_both_touched"}
        if target_hit:
            return {"exit_price": target, "reason": "take_profit",
                    "assumption": "target_filled_at_level_no_price_improvement"}
    else:
        stop_hit, target_hit = h >= stop, l <= target
        if stop_hit:
            return {"exit_price": max(o, stop), "reason": "stop_loss",
                    "assumption": "stop_first_if_both_touched"}
        if target_hit:
            return {"exit_price": target, "reason": "take_profit",
                    "assumption": "target_filled_at_level_no_price_improvement"}
    return None
