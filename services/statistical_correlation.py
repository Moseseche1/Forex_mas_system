"""Read-only statistical return-correlation diagnostics for local Exness MT5 candles.

This module is deliberately pure: it consumes completed candle payloads from the
local MT5 market-data adapter and never connects to a broker or authorizes trades.
"""
from __future__ import annotations

from datetime import datetime, timezone
from math import exp, isfinite, log, sqrt
from typing import Any


class CorrelationDataUnavailable(ValueError):
    """Raised when candle inputs cannot support a trustworthy correlation result."""


def _utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    mean_left = sum(left) / len(left)
    mean_right = sum(right) / len(right)
    centered_left = [value - mean_left for value in left]
    centered_right = [value - mean_right for value in right]
    sum_left = sum(value * value for value in centered_left)
    sum_right = sum(value * value for value in centered_right)
    if sum_left <= 0 or sum_right <= 0:
        return None
    covariance = sum(a * b for a, b in zip(centered_left, centered_right))
    result = covariance / sqrt(sum_left * sum_right)
    return max(-1.0, min(1.0, result))


class StatisticalCorrelation:
    """Calculate Pearson correlation from exactly timestamp-aligned log returns.

    Only local MT5 completed candles are accepted. Returns are formed only from
    adjacent bars separated by exactly one timeframe interval. Missing bars are
    never forward-filled, interpolated, or treated as zero returns.
    """

    @staticmethod
    def analyze(
        candles_by_symbol: dict[str, dict],
        *,
        timeframe: str,
        min_samples: int = 100,
        window: int = 200,
        max_capture_age_seconds: float = 300.0,
        now: datetime | None = None,
    ) -> dict:
        if not isinstance(candles_by_symbol, dict) or len(candles_by_symbol) < 2:
            raise ValueError("candles_by_symbol must contain at least two exact broker symbols")
        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 3:
            raise ValueError("min_samples must be an integer of at least 3")
        if isinstance(window, bool) or not isinstance(window, int) or window < min_samples:
            raise ValueError("window must be an integer greater than or equal to min_samples")
        if isinstance(max_capture_age_seconds, bool) or not isinstance(max_capture_age_seconds, (int, float)) or not isfinite(float(max_capture_age_seconds)) or max_capture_age_seconds <= 0:
            raise ValueError("max_capture_age_seconds must be positive and finite")
        if not isinstance(timeframe, str) or not timeframe.strip():
            raise ValueError("timeframe is required")

        reference_now = now or datetime.now(timezone.utc)
        if reference_now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        reference_now = reference_now.astimezone(timezone.utc)
        series: dict[str, dict[tuple[int, int], float]] = {}
        metadata: dict[str, dict] = {}
        blocked: dict[str, str] = {}

        for symbol, payload in candles_by_symbol.items():
            if not isinstance(symbol, str) or not symbol.strip() or not isinstance(payload, dict):
                blocked[str(symbol)] = "invalid_symbol_or_payload"
                continue
            if payload.get("source") != "metatrader5_local_terminal":
                blocked[symbol] = "non_mt5_candle_source"
                continue
            if payload.get("timeframe") != timeframe:
                blocked[symbol] = "timeframe_mismatch"
                continue
            if payload.get("closed_candles_only") is not True:
                blocked[symbol] = "forming_or_unverified_candles"
                continue
            if payload.get("data_quality") not in {"valid", "valid_with_time_gaps"}:
                blocked[symbol] = "degraded_candle_quality"
                continue
            if payload.get("validation_errors"):
                blocked[symbol] = "candle_validation_errors"
                continue
            interval = payload.get("interval_seconds")
            if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
                blocked[symbol] = "invalid_timeframe_interval"
                continue
            captured_at = _utc(payload.get("captured_at"))
            if captured_at is None:
                blocked[symbol] = "missing_or_invalid_capture_timestamp"
                continue
            capture_age = (reference_now - captured_at).total_seconds()
            if capture_age < 0 or capture_age > float(max_capture_age_seconds):
                blocked[symbol] = "stale_or_future_candle_capture"
                continue
            bars = payload.get("bars")
            if not isinstance(bars, list) or len(bars) < 2:
                blocked[symbol] = "insufficient_candle_history"
                continue

            closes: list[tuple[int, float]] = []
            invalid = False
            for bar in bars:
                if not isinstance(bar, dict):
                    invalid = True
                    break
                stamp = bar.get("time_unix")
                close = bar.get("close")
                if isinstance(stamp, bool) or not isinstance(stamp, int):
                    invalid = True
                    break
                if isinstance(close, bool):
                    invalid = True
                    break
                try:
                    price = float(close)
                except (TypeError, ValueError):
                    invalid = True
                    break
                if not isfinite(price) or price <= 0:
                    invalid = True
                    break
                closes.append((stamp, price))
            if invalid or len(closes) != len(bars):
                blocked[symbol] = "invalid_or_non_finite_close"
                continue
            stamps = [stamp for stamp, _ in closes]
            if stamps != sorted(stamps):
                blocked[symbol] = "out_of_order_candles"
                continue
            if len(set(stamps)) != len(stamps):
                blocked[symbol] = "duplicate_candle_timestamps"
                continue

            returns: dict[tuple[int, int], float] = {}
            for (previous_time, previous_close), (current_time, current_close) in zip(closes, closes[1:]):
                if current_time - previous_time != interval:
                    continue
                returns[(previous_time, current_time)] = log(current_close / previous_close)
            series[symbol] = returns
            metadata[symbol] = {
                "capture_age_seconds": round(capture_age, 3),
                "last_candle_timestamp": datetime.fromtimestamp(stamps[-1], timezone.utc).isoformat(),
                "closed_candle_count": len(closes),
                "usable_adjacent_returns": len(returns),
                "gap_count": max(0, len(closes) - 1 - len(returns)),
            }

        symbols = sorted(series)
        matrix = {symbol: {} for symbol in sorted(candles_by_symbol) if symbol in series}
        pair_results = []
        for left_index, left_symbol in enumerate(symbols):
            own_count = len(series[left_symbol])
            matrix[left_symbol][left_symbol] = 1.0 if own_count >= min_samples else None
            for right_symbol in symbols[left_index + 1:]:
                common_keys = sorted(set(series[left_symbol]) & set(series[right_symbol]))
                all_left = [series[left_symbol][key] for key in common_keys]
                all_right = [series[right_symbol][key] for key in common_keys]
                used = min(len(common_keys), window)
                left_values, right_values = all_left[-used:], all_right[-used:]
                correlation = _pearson(left_values, right_values) if used >= min_samples else None

                previous_correlation = None
                if len(common_keys) >= window + min_samples:
                    previous_start = max(0, len(common_keys) - 2 * window)
                    previous_end = len(common_keys) - window
                    previous_correlation = _pearson(
                        all_left[previous_start:previous_end],
                        all_right[previous_start:previous_end],
                    )
                pair = {
                    "symbols": [left_symbol, right_symbol],
                    "correlation": correlation,
                    "status": "calculated_diagnostic_only" if correlation is not None else "blocked_insufficient_or_constant_returns",
                    "aligned_return_count": len(common_keys),
                    "sample_count": used,
                    "minimum_required": min_samples,
                    "window": window,
                    "first_aligned_return_end": datetime.fromtimestamp(common_keys[0][1], timezone.utc).isoformat() if common_keys else None,
                    "last_aligned_return_end": datetime.fromtimestamp(common_keys[-1][1], timezone.utc).isoformat() if common_keys else None,
                    "previous_window_correlation": previous_correlation,
                    "absolute_window_change": abs(correlation - previous_correlation) if correlation is not None and previous_correlation is not None else None,
                }
                pair_results.append(pair)
                matrix[left_symbol][right_symbol] = correlation
                matrix[right_symbol][left_symbol] = correlation

        for symbol in matrix:
            for other in matrix:
                matrix[symbol].setdefault(other, None)

        return {
            "provider": "olympus_statistical_correlation",
            "status": "calculated_diagnostic_only" if pair_results and any(row["correlation"] is not None for row in pair_results) else "blocked_insufficient_synchronized_data",
            "timeframe": timeframe,
            "return_method": "natural_log_close_to_close",
            "correlation_method": "pearson",
            "alignment": "exact_adjacent_closed_candle_interval_endpoints",
            "forward_fill_used": False,
            "interpolation_used": False,
            "minimum_samples": min_samples,
            "rolling_window": window,
            "symbols": symbols,
            "correlation_matrix": matrix,
            "pairs": pair_results,
            "symbol_metadata": metadata,
            "blocked_symbols": blocked,
            "portfolio_currency_overlap_is_separate": True,
            "approval_ready": False,
            "research_only": True,
            "read_only": True,
            "live_execution_enabled": False,
            "orders_submitted": 0,
        }
