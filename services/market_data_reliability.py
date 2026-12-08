"""Read-only reliability diagnostics for captured MT5 candle history.

This module does not fetch data, infer broker sessions, or authorize trading.
Session closures must be supplied as explicit UTC intervals by the operator.
"""
from __future__ import annotations
from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Any


def _utc(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _bar_signature(bar: dict) -> tuple:
    return tuple(bar.get(key) for key in ("open", "high", "low", "close", "tick_volume", "spread_points"))


def _fingerprint(bars: list[dict]) -> str:
    canonical = [{"time_unix": bar.get("time_unix"), "values": _bar_signature(bar)} for bar in bars]
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)
    return sha256(raw.encode("utf-8")).hexdigest()


def analyze_candle_reliability(payload: dict, *, closed_intervals_utc: list[dict] | None = None,
                               now: datetime | None = None, max_capture_age_seconds: float = 300.0) -> dict:
    """Classify candle gaps without filling data or guessing broker sessions."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a candle response object")
    interval, bars = payload.get("interval_seconds"), payload.get("bars")
    if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
        raise ValueError("interval_seconds must be a positive integer")
    if not isinstance(bars, list) or not bars:
        raise ValueError("payload must contain at least one candle")
    if max_capture_age_seconds <= 0:
        raise ValueError("max_capture_age_seconds must be positive")

    closures = []
    for item in closed_intervals_utc or []:
        if not isinstance(item, dict):
            raise ValueError("each closure interval must be an object")
        start, end = _utc(item.get("start")), _utc(item.get("end"))
        if start is None or end is None or end <= start:
            raise ValueError("closure intervals require valid increasing timezone-aware ISO timestamps")
        closures.append((start.timestamp(), end.timestamp()))

    errors = list(payload.get("validation_errors") or [])
    timestamps = []
    for bar in bars:
        if not isinstance(bar, dict):
            errors.append("malformed_bar_object")
            continue
        ts = bar.get("time_unix")
        if isinstance(ts, bool) or not isinstance(ts, int) or ts <= 0:
            errors.append("invalid_bar_timestamp")
            continue
        timestamps.append(ts)
    if timestamps != sorted(timestamps):
        errors.append("out_of_order_candles")
    if len(timestamps) != len(set(timestamps)):
        errors.append("duplicate_candle_timestamps")

    ordered = sorted(set(timestamps))
    gaps = []
    for left, right in zip(ordered, ordered[1:]):
        missing_start, missing_end = left + interval, right
        if missing_end - missing_start <= interval * 0.5:
            continue
        closure = any(start <= missing_start and end >= missing_end for start, end in closures)
        gaps.append({
            "from_utc": datetime.fromtimestamp(missing_start, timezone.utc).isoformat(),
            "to_utc": datetime.fromtimestamp(missing_end, timezone.utc).isoformat(),
            "duration_seconds": missing_end - missing_start,
            "classification": "configured_session_closure" if closure else "unclassified_gap",
        })

    captured = _utc(payload.get("captured_at"))
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    age = (current.astimezone(timezone.utc) - captured).total_seconds() if captured else None
    fresh = age is not None and 0 <= age <= max_capture_age_seconds
    unclassified = sum(g["classification"] == "unclassified_gap" for g in gaps)
    closure_count = len(gaps) - unclassified
    status = "degraded" if errors else (
        "hold_for_review" if not fresh or unclassified else
        "reliable_with_configured_closures" if closure_count else "reliable"
    )
    return {
        "status": status, "symbol": payload.get("symbol"), "timeframe": payload.get("timeframe"),
        "source": payload.get("source"), "bar_count": len(timestamps),
        "capture_age_seconds": round(age, 3) if age is not None else None,
        "capture_fresh": fresh, "capture_fingerprint": _fingerprint(bars),
        "gap_count": len(gaps), "configured_session_closure_gap_count": closure_count,
        "unclassified_gap_count": unclassified, "gaps": gaps,
        "validation_errors": sorted(set(errors)),
        "note": "No gaps are filled. Only gaps fully covered by operator-supplied UTC closure intervals are classified as session closures; broker holidays and DST changes require an updated calendar.",
        "read_only": True, "approval_ready": False,
        "live_execution_enabled": False, "orders_submitted": 0,
    }


def compare_candle_captures(previous: dict, current: dict) -> dict:
    """Compare two captures of the same exact broker symbol and timeframe."""
    if not isinstance(previous, dict) or not isinstance(current, dict):
        raise ValueError("both captures must be objects")
    identity = ("symbol", "timeframe", "source")
    if any(previous.get(key) != current.get(key) for key in identity):
        raise ValueError("captures must have matching symbol, timeframe, and source")
    old_bars, new_bars = previous.get("bars"), current.get("bars")
    if not isinstance(old_bars, list) or not isinstance(new_bars, list):
        raise ValueError("both captures must contain candle lists")
    old = {bar.get("time_unix"): bar for bar in old_bars if isinstance(bar, dict)}
    new = {bar.get("time_unix"): bar for bar in new_bars if isinstance(bar, dict)}
    shared = sorted(set(old) & set(new))
    revised = [ts for ts in shared if _bar_signature(old[ts]) != _bar_signature(new[ts])]
    added, removed = sorted(set(new) - set(old)), sorted(set(old) - set(new))
    identical = _fingerprint(old_bars) == _fingerprint(new_bars)
    status = "hold_for_review" if revised else (
        "unchanged_capture" if identical else
        "no_overlap_to_compare" if not shared else "consistent_progress"
    )
    return {
        "status": status, "symbol": current.get("symbol"), "timeframe": current.get("timeframe"),
        "overlapping_bar_count": len(shared), "new_bar_count": len(added),
        "removed_bar_count": len(removed), "revised_closed_bar_timestamps": revised,
        "previous_fingerprint": _fingerprint(old_bars), "current_fingerprint": _fingerprint(new_bars),
        "note": "A changed or missing historical bar is surfaced for review; captures are never silently reconciled.",
        "read_only": True, "approval_ready": False,
        "live_execution_enabled": False, "orders_submitted": 0,
    }
