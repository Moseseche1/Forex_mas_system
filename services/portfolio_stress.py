"""Historical synchronized portfolio stress diagnostics.

Uses completed local Exness MT5 candles to replay one-bar adverse and favorable
market scenarios against a supplied read-only open-position snapshot. No broker
connection, order execution, VaR claim, or trading authorization is provided.
"""
from __future__ import annotations

from datetime import datetime, timezone
from math import exp, isfinite
from typing import Any


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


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


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


class PortfolioHistoricalStress:
    """Replay exact synchronized one-bar MT5 log-return scenarios."""

    @staticmethod
    def analyze(
        snapshot: dict,
        instruments: dict[str, dict],
        quotes: dict[str, dict],
        candles_by_symbol: dict[str, dict],
        *,
        timeframe: str,
        min_scenarios: int = 100,
        max_capture_age_seconds: float = 300.0,
        max_quote_age_seconds: float = 15.0,
        now: datetime | None = None,
    ) -> dict:
        if not isinstance(snapshot, dict) or not isinstance(instruments, dict):
            raise ValueError("snapshot and instruments must be dictionaries")
        if not isinstance(quotes, dict) or not isinstance(candles_by_symbol, dict):
            raise ValueError("quotes and candles_by_symbol must be dictionaries")
        if isinstance(min_scenarios, bool) or not isinstance(min_scenarios, int) or min_scenarios < 3:
            raise ValueError("min_scenarios must be an integer of at least 3")
        if not isinstance(timeframe, str) or not timeframe.strip():
            raise ValueError("timeframe is required")
        for name, value in (("max_capture_age_seconds", max_capture_age_seconds),
                            ("max_quote_age_seconds", max_quote_age_seconds)):
            number = _num(value)
            if number is None or number <= 0:
                raise ValueError(f"{name} must be positive and finite")

        reference_now = now or datetime.now(timezone.utc)
        if reference_now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        reference_now = reference_now.astimezone(timezone.utc)

        positions = snapshot.get("positions")
        if not isinstance(positions, list) or not positions:
            return PortfolioHistoricalStress._blocked("blocked_no_open_positions", ["open_positions_unavailable"])

        normalized_positions = []
        errors = []
        for index, position in enumerate(positions):
            if not isinstance(position, dict):
                errors.append(f"position_{index}_invalid")
                continue
            symbol = position.get("symbol")
            spec = instruments.get(symbol) if isinstance(symbol, str) else None
            quote = quotes.get(symbol) if isinstance(symbol, str) else None
            if not isinstance(spec, dict):
                errors.append(f"position_{index}_instrument_metadata_missing")
                continue
            if not isinstance(quote, dict):
                errors.append(f"position_{index}_quote_missing")
                continue
            base, counter = spec.get("currency_base"), spec.get("currency_profit")
            contract = _num(spec.get("trade_contract_size"))
            lots = _num(position.get("volume"))
            entry = _num(position.get("entry_price"))
            side = position.get("side")
            bid, ask = _num(quote.get("bid")), _num(quote.get("ask"))
            quote_age = _num(quote.get("quote_age_seconds"))
            if not (isinstance(base, str) and len(base) == 3 and base.isupper()
                    and isinstance(counter, str) and len(counter) == 3 and counter.isupper()
                    and base != counter):
                errors.append(f"position_{index}_invalid_currency_metadata")
                continue
            if contract is None or contract <= 0 or lots is None or lots <= 0 or entry is None or entry <= 0 or side not in {"buy", "sell"}:
                errors.append(f"position_{index}_invalid_size_or_entry")
                continue
            if (spec.get("research_eligible") is not True
                    or quote.get("source") != "metatrader5_local_terminal"
                    or quote.get("is_fresh") is not True
                    or bid is None or ask is None or bid <= 0 or ask < bid
                    or quote_age is None or quote_age < 0 or quote_age > float(max_quote_age_seconds)):
                errors.append(f"position_{index}_quote_or_instrument_not_eligible")
                continue
            normalized_positions.append({
                "position_index": index, "symbol": symbol, "base_currency": base,
                "quote_currency": counter, "signed_base_units": lots * contract * (1.0 if side == "buy" else -1.0),
                "current_mid": (bid + ask) / 2.0, "volume_lots": lots,
            })

        if errors:
            return PortfolioHistoricalStress._blocked("blocked_incomplete_position_inputs", errors)
        symbols = sorted({row["symbol"] for row in normalized_positions})
        series = {}
        candle_metadata = {}
        for symbol in symbols:
            payload = candles_by_symbol.get(symbol)
            if not isinstance(payload, dict):
                errors.append(f"{symbol}:candles_missing")
                continue
            if payload.get("source") != "metatrader5_local_terminal":
                errors.append(f"{symbol}:non_mt5_candle_source")
                continue
            if payload.get("timeframe") != timeframe:
                errors.append(f"{symbol}:timeframe_mismatch")
                continue
            if payload.get("closed_candles_only") is not True:
                errors.append(f"{symbol}:forming_or_unverified_candles")
                continue
            if payload.get("data_quality") not in {"valid", "valid_with_time_gaps"} or payload.get("validation_errors"):
                errors.append(f"{symbol}:degraded_or_invalid_candles")
                continue
            interval = payload.get("interval_seconds")
            if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
                errors.append(f"{symbol}:invalid_timeframe_interval")
                continue
            captured = _utc(payload.get("captured_at"))
            if captured is None:
                errors.append(f"{symbol}:invalid_capture_timestamp")
                continue
            capture_age = (reference_now - captured).total_seconds()
            if capture_age < 0 or capture_age > float(max_capture_age_seconds):
                errors.append(f"{symbol}:stale_or_future_candle_capture")
                continue
            bars = payload.get("bars")
            if not isinstance(bars, list) or len(bars) < 2:
                errors.append(f"{symbol}:insufficient_candle_history")
                continue
            closes = []
            for bar in bars:
                if not isinstance(bar, dict):
                    errors.append(f"{symbol}:invalid_candle")
                    break
                stamp, close = bar.get("time_unix"), _num(bar.get("close"))
                if isinstance(stamp, bool) or not isinstance(stamp, int) or close is None or close <= 0:
                    errors.append(f"{symbol}:invalid_candle")
                    break
                closes.append((stamp, close))
            if f"{symbol}:invalid_candle" in errors:
                continue
            stamps = [row[0] for row in closes]
            if stamps != sorted(stamps):
                errors.append(f"{symbol}:out_of_order_candles")
                continue
            if len(stamps) != len(set(stamps)):
                errors.append(f"{symbol}:duplicate_candle_timestamps")
                continue
            if stamps[-1] > int(captured.timestamp()):
                errors.append(f"{symbol}:future_candle_timestamp")
                continue
            returns = {}
            for (previous_time, previous_close), (current_time, current_close) in zip(closes, closes[1:]):
                if current_time - previous_time == interval:
                    returns[(previous_time, current_time)] = current_close / previous_close - 1.0
            series[symbol] = returns
            candle_metadata[symbol] = {
                "closed_candle_count": len(closes),
                "usable_adjacent_returns": len(returns),
                "gap_count": max(0, len(closes) - 1 - len(returns)),
                "last_candle_timestamp": datetime.fromtimestamp(stamps[-1], timezone.utc).isoformat(),
                "capture_age_seconds": round(capture_age, 3),
            }

        if errors:
            return PortfolioHistoricalStress._blocked("blocked_invalid_market_data", errors)
        common_intervals = set.intersection(*(set(series[symbol]) for symbol in symbols))
        common_intervals = sorted(common_intervals)
        if len(common_intervals) < min_scenarios:
            return PortfolioHistoricalStress._blocked(
                "blocked_insufficient_synchronized_scenarios",
                [f"only_{len(common_intervals)}_synchronized_scenarios_available"],
                symbols=symbols, synchronized_scenario_count=len(common_intervals),
                minimum_required=min_scenarios, candle_metadata=candle_metadata,
            )

        from services.currency_conversion import CurrencyConversionGraph

        converter = CurrencyConversionGraph(max_quote_age_seconds=float(max_quote_age_seconds))
        account = snapshot.get("account") or {}
        account_currency = account.get("currency")
        if not isinstance(account_currency, str) or len(account_currency) != 3 or not account_currency.isupper():
            return PortfolioHistoricalStress._blocked("blocked_account_currency_unavailable", ["account_currency_unavailable"])

        scenario_rows = []
        for start_time, end_time in common_intervals:
            pnl_by_currency = {}
            for position in normalized_positions:
                simple_return = series[position["symbol"]][(start_time, end_time)]
                price_change = position["current_mid"] * simple_return
                quote_pnl = position["signed_base_units"] * price_change
                ccy = position["quote_currency"]
                pnl_by_currency[ccy] = pnl_by_currency.get(ccy, 0.0) + quote_pnl
            exposure_rows = [{"currency": ccy, "net_units": amount} for ccy, amount in sorted(pnl_by_currency.items())]
            converted = converter.convert(exposure_rows, account_currency, instruments, quotes)
            if not converted.get("conversion_complete"):
                return PortfolioHistoricalStress._blocked(
                    "blocked_scenario_currency_conversion",
                    converted.get("blocking_reasons") or ["scenario_pnl_conversion_unavailable"],
                    symbols=symbols, synchronized_scenario_count=len(common_intervals),
                    minimum_required=min_scenarios, candle_metadata=candle_metadata,
                )
            pnl = converted.get("net_account_currency_amount")
            if _num(pnl) is None:
                return PortfolioHistoricalStress._blocked("blocked_invalid_converted_pnl", ["scenario_pnl_not_finite"])
            scenario_rows.append({
                "interval_start": datetime.fromtimestamp(start_time, timezone.utc).isoformat(),
                "interval_end": datetime.fromtimestamp(end_time, timezone.utc).isoformat(),
                "pnl_account_currency": pnl,
                "pnl_by_quote_currency": pnl_by_currency,
            })

        pnls = [row["pnl_account_currency"] for row in scenario_rows]
        worst = min(scenario_rows, key=lambda row: row["pnl_account_currency"])
        best = max(scenario_rows, key=lambda row: row["pnl_account_currency"])
        equity = _num(account.get("equity"))
        worst_loss_fraction = (-worst["pnl_account_currency"] / equity) if equity and equity > 0 else None
        return {
            "provider": "olympus_portfolio_historical_stress",
            "status": "calculated_historical_diagnostic_only",
            "timeframe": timeframe,
            "scenario_method": "synchronized_one_bar_historical_simple_returns",
            "scenario_count": len(scenario_rows),
            "symbols": symbols,
            "first_scenario_end": scenario_rows[0]["interval_end"],
            "last_scenario_end": scenario_rows[-1]["interval_end"],
            "worst_historical_scenario": worst,
            "best_historical_scenario": best,
            "median_scenario_pnl_account_currency": _percentile(pnls, 0.5),
            "fifth_percentile_scenario_pnl_account_currency": _percentile(pnls, 0.05),
            "worst_historical_loss_fraction_of_equity": worst_loss_fraction,
            "account_currency": account_currency,
            "candle_metadata": candle_metadata,
            "portfolio_currency_overlap_is_separate": True,
            "statistical_correlation_is_separate": True,
            "is_var_or_expected_shortfall": False,
            "is_forecast": False,
            "approval_ready": False,
            "portfolio_evidence_verified": snapshot.get("portfolio_evidence_verified") is True,
            "research_only": True,
            "read_only": True,
            "live_execution_enabled": False,
            "orders_submitted": 0,
        }

    @staticmethod
    def _blocked(status: str, reasons: list[str], **details) -> dict:
        return {
            "provider": "olympus_portfolio_historical_stress",
            "status": status,
            "blocking_reasons": sorted(set(reasons)),
            "scenario_count": 0,
            "worst_historical_scenario": None,
            "best_historical_scenario": None,
            "is_var_or_expected_shortfall": False,
            "approval_ready": False,
            "research_only": True,
            "read_only": True,
            "live_execution_enabled": False,
            "orders_submitted": 0,
            **details,
        }
