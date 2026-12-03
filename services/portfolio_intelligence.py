"""Read-only FX currency exposure and portfolio risk diagnostics.

Currency legs are reported in native currency units. They are deliberately not
summed across currencies or converted to account currency without a separately
verified FX conversion graph. This module never approves broker execution.
"""
from __future__ import annotations

from collections import defaultdict
from math import isfinite
from typing import Any


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def _valid_currency(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 3 and value.isalpha() and value.isupper()


class PortfolioIntelligence:
    """Pure calculator over a read-only MT5 snapshot and broker symbol metadata."""

    @staticmethod
    def analyze(snapshot: dict, instruments: dict[str, dict], *,
                max_open_risk_fraction: float = 0.03) -> dict:
        if not isinstance(snapshot, dict) or not isinstance(instruments, dict):
            raise ValueError("snapshot and instruments must be dictionaries")
        cap = _number(max_open_risk_fraction)
        if cap is None or not 0 < cap <= 0.03:
            raise ValueError("max_open_risk_fraction must be in (0, 3%]")

        account = snapshot.get("account") or {}
        equity = _number(account.get("equity"))
        account_currency = account.get("currency")
        if equity is None or equity <= 0:
            equity = None

        totals = defaultdict(float)
        gross_totals = defaultdict(float)
        position_rows = []
        errors = []
        pair_currency_sets = []
        for index, position in enumerate(snapshot.get("positions") or []):
            symbol = position.get("symbol") if isinstance(position, dict) else None
            spec = instruments.get(symbol) if isinstance(symbol, str) else None
            if not isinstance(spec, dict):
                errors.append(f"position_{index}_instrument_metadata_missing")
                position_rows.append({"symbol": symbol or "unknown", "exposure_status": "unverifiable"})
                continue

            base = spec.get("currency_base")
            quote = spec.get("currency_profit")
            contract = _number(spec.get("trade_contract_size"))
            lots = _number(position.get("volume"))
            entry = _number(position.get("entry_price"))
            side = position.get("side")
            if not _valid_currency(base) or not _valid_currency(quote) or base == quote:
                errors.append(f"position_{index}_invalid_currency_metadata")
                position_rows.append({"symbol": symbol, "exposure_status": "unverifiable"})
                continue
            if contract is None or contract <= 0 or lots is None or lots <= 0 or entry is None or entry <= 0 or side not in {"buy", "sell"}:
                errors.append(f"position_{index}_invalid_size_or_price")
                position_rows.append({"symbol": symbol, "exposure_status": "unverifiable"})
                continue

            signed_base = lots * contract * (1.0 if side == "buy" else -1.0)
            signed_quote = -signed_base * entry
            totals[base] += signed_base
            totals[quote] += signed_quote
            gross_totals[base] += abs(signed_base)
            gross_totals[quote] += abs(signed_quote)
            pair_currency_sets.append({"position_index": index, "currencies": {base, quote}})
            position_rows.append({
                "position_index": index, "symbol": symbol, "side": side, "volume_lots": lots,
                "contract_size": contract, "entry_price": entry,
                "base_currency": base, "base_exposure_units": signed_base,
                "quote_currency": quote, "quote_exposure_units": signed_quote,
                "exposure_status": "calculated_native_units",
            })

        currency_exposure = [
            {"currency": currency, "net_units": amount, "gross_units": gross_totals[currency]}
            for currency, amount in sorted(totals.items())
        ]
        gross_currency_exposure = [
            {"currency": currency, "net_units": amount}
            for currency, amount in sorted(gross_totals.items())
        ]
        overlap = []
        for left in range(len(pair_currency_sets)):
            for right in range(left + 1, len(pair_currency_sets)):
                left_row, right_row = pair_currency_sets[left], pair_currency_sets[right]
                shared = sorted(left_row["currencies"] & right_row["currencies"])
                if shared:
                    overlap.append({
                        "position_indices": [left_row["position_index"], right_row["position_index"]],
                        "shared_currencies": shared,
                    })

        risk_complete = snapshot.get("position_risk_complete") is True
        risk_fraction = _number(snapshot.get("open_risk_fraction"))
        risk_amount = _number(snapshot.get("open_risk_amount"))
        if not risk_complete or risk_fraction is None or risk_fraction < 0 or risk_amount is None or risk_amount < 0:
            errors.append("account_currency_open_risk_unverifiable")
            risk_status = "blocked_incomplete_position_risk"
        elif risk_fraction > cap:
            risk_status = "blocked_aggregate_risk_cap_exceeded"
        else:
            risk_status = "within_configured_aggregate_risk_cap"

        provenance_verified = snapshot.get("portfolio_evidence_verified") is True
        if not provenance_verified:
            errors.append("portfolio_provenance_not_verified")
        if equity is None or not _valid_currency(account_currency):
            errors.append("account_equity_or_currency_unavailable")

        approval_ready = not errors and provenance_verified and risk_status == "within_configured_aggregate_risk_cap"
        return {
            "provider": "olympus_portfolio_intelligence",
            "account_currency": account_currency if _valid_currency(account_currency) else None,
            "equity": equity,
            "position_count": len(snapshot.get("positions") or []),
            "positions": position_rows,
            "currency_exposure": currency_exposure,
            "gross_currency_exposure": gross_currency_exposure,
            "currency_exposure_units_note": "Native currency units only; values across different currencies are not additive and are not account-currency risk.",
            "shared_currency_pairs": overlap,
            "open_risk_fraction": risk_fraction if risk_complete else None,
            "open_risk_amount_account_currency": risk_amount if risk_complete else None,
            "max_open_risk_fraction": cap,
            "risk_status": risk_status,
            "exposure_complete": not any("position_" in error for error in errors),
            "portfolio_evidence_verified": provenance_verified,
            "approval_ready": approval_ready,
            "blocking_reasons": sorted(set(errors)),
            "read_only": True, "research_only": True,
            "live_execution_enabled": False, "orders_submitted": 0,
        }

    @staticmethod
    def analyze_with_conversion(snapshot: dict, instruments: dict[str, dict],
                                quotes: dict[str, dict], *,
                                max_open_risk_fraction: float = 0.03) -> dict:
        """Run portfolio diagnostics and attach broker-native account-currency conversion.

        Quotes must be keyed by exact broker symbol and come from the local
        MT5MarketDataProvider. This remains a diagnostic; it never approves orders.
        """
        if not isinstance(quotes, dict):
            raise ValueError("quotes must be a dictionary keyed by exact broker symbol")
        result = PortfolioIntelligence.analyze(
            snapshot, instruments, max_open_risk_fraction=max_open_risk_fraction
        )
        if not result["exposure_complete"]:
            result["currency_conversion"] = {
                "conversion_complete": False,
                "status": "blocked_incomplete_native_exposure",
                "blocking_reasons": ["portfolio_currency_exposure_incomplete"],
                "live_execution_enabled": False,
                "orders_submitted": 0,
            }
        elif not _valid_currency(result["account_currency"]):
            result["currency_conversion"] = {
                "conversion_complete": False,
                "status": "blocked_account_currency_unavailable",
                "blocking_reasons": ["account_currency_unavailable"],
                "live_execution_enabled": False,
                "orders_submitted": 0,
            }
        else:
            from services.currency_conversion import CurrencyConversionGraph

            conversion = CurrencyConversionGraph().convert(
                result["currency_exposure"],
                result["account_currency"],
                instruments,
                quotes,
            )
            conversion["status"] = (
                "complete_diagnostic_only"
                if conversion["conversion_complete"]
                else "blocked_incomplete_conversion"
            )
            result["currency_conversion"] = conversion
        result["currency_conversion_note"] = (
            "Converted exposure is a valuation diagnostic, not stop-loss risk, "
            "margin usage, or permission to trade."
        )
        result["approval_ready"] = False
        result["live_execution_enabled"] = False
        result["orders_submitted"] = 0
        return result

    @staticmethod
    def analyze_with_concentration(snapshot: dict, instruments: dict[str, dict],
                                   quotes: dict[str, dict], *,
                                   max_open_risk_fraction: float = 0.03) -> dict:
        """Attach gross currency concentration diagnostics using broker-native quotes.

        Gross legs are summed before netting, so opposing positions cannot hide
        currency turnover. This is a currency concentration diagnostic, not a
        return-correlation or portfolio-risk approval model.
        """
        result = PortfolioIntelligence.analyze_with_conversion(
            snapshot, instruments, quotes,
            max_open_risk_fraction=max_open_risk_fraction,
        )
        gross_exposure = result.get("gross_currency_exposure", [])
        if not result["exposure_complete"]:
            concentration = {
                "status": "blocked_incomplete_native_exposure",
                "concentration_complete": False,
                "blocking_reasons": ["portfolio_currency_exposure_incomplete"],
            }
        elif not _valid_currency(result["account_currency"]):
            concentration = {
                "status": "blocked_account_currency_unavailable",
                "concentration_complete": False,
                "blocking_reasons": ["account_currency_unavailable"],
            }
        elif not gross_exposure:
            concentration = {
                "status": "no_open_fx_exposure",
                "concentration_complete": True,
                "account_currency": result["account_currency"],
                "gross_converted_exposure": 0.0,
                "currency_shares": [],
                "hhi": None,
                "effective_currency_count": None,
                "largest_currency": None,
                "largest_currency_share": None,
                "blocking_reasons": [],
            }
        else:
            from services.currency_conversion import CurrencyConversionGraph

            converted = CurrencyConversionGraph().convert(
                gross_exposure, result["account_currency"], instruments, quotes
            )
            rows = converted["conversions"]
            total = sum(
                row["converted_account_amount"]
                for row in rows if row.get("status") == "converted"
            )
            if not converted["conversion_complete"] or total <= 0:
                concentration = {
                    "status": "blocked_incomplete_gross_conversion",
                    "concentration_complete": False,
                    "account_currency": result["account_currency"],
                    "gross_converted_exposure": None,
                    "currency_shares": rows,
                    "hhi": None,
                    "effective_currency_count": None,
                    "largest_currency": None,
                    "largest_currency_share": None,
                    "blocking_reasons": converted["blocking_reasons"] or ["gross_exposure_total_unavailable"],
                }
            else:
                shares = []
                for row in rows:
                    value = row["converted_account_amount"]
                    shares.append({
                        "currency": row["currency"],
                        "gross_native_units": row["native_units"],
                        "gross_account_currency_amount": value,
                        "share": value / total,
                        "conversion_path": row.get("path", []),
                    })
                shares.sort(key=lambda row: (-row["share"], row["currency"]))
                hhi = sum(row["share"] ** 2 for row in shares)
                concentration = {
                    "status": "calculated_diagnostic_only",
                    "concentration_complete": True,
                    "account_currency": result["account_currency"],
                    "gross_converted_exposure": total,
                    "currency_shares": shares,
                    "hhi": hhi,
                    "effective_currency_count": 1.0 / hhi if hhi > 0 else None,
                    "largest_currency": shares[0]["currency"] if shares else None,
                    "largest_currency_share": shares[0]["share"] if shares else None,
                    "blocking_reasons": [],
                }
        result["currency_concentration"] = concentration
        result["currency_concentration_note"] = (
            "Gross currency concentration is calculated before netting offsetting positions. "
            "It is not statistical correlation, stop-loss risk, margin usage, or trade permission."
        )
        result["approval_ready"] = False
        result["live_execution_enabled"] = False
        result["orders_submitted"] = 0
        return result



    @staticmethod
    def analyze_with_market_risk(
        snapshot: dict,
        instruments: dict[str, dict],
        quotes: dict[str, dict],
        candles_by_symbol: dict[str, dict],
        *,
        timeframe: str,
        min_correlation_samples: int = 100,
        correlation_window: int = 200,
        min_stress_scenarios: int = 100,
        max_capture_age_seconds: float = 300.0,
    ) -> dict:
        """Combine exposure, concentration, correlation and historical stress diagnostics.

        This is an aggregation convenience only. Each diagnostic keeps its own
        data-quality status and limitations; none can authorize broker execution.
        """
        if not isinstance(candles_by_symbol, dict):
            raise ValueError("candles_by_symbol must be a dictionary")
        result = PortfolioIntelligence.analyze_with_concentration(
            snapshot, instruments, quotes
        )
        positions = snapshot.get("positions") if isinstance(snapshot, dict) else None
        symbols = sorted({
            row.get("symbol") for row in (positions or [])
            if isinstance(row, dict) and isinstance(row.get("symbol"), str)
        })
        selected_candles = {
            symbol: candles_by_symbol[symbol]
            for symbol in symbols if symbol in candles_by_symbol
        }

        from services.statistical_correlation import StatisticalCorrelation
        from services.portfolio_stress import PortfolioHistoricalStress

        try:
            correlation = StatisticalCorrelation.analyze(
                selected_candles,
                timeframe=timeframe,
                min_samples=min_correlation_samples,
                window=max(correlation_window, min_correlation_samples),
                max_capture_age_seconds=max_capture_age_seconds,
            )
        except ValueError as exc:
            correlation = {
                "provider": "olympus_statistical_correlation",
                "status": "blocked_insufficient_or_invalid_inputs",
                "blocking_reasons": [str(exc)],
                "correlation_matrix": {},
                "pairs": [],
                "approval_ready": False,
                "research_only": True,
                "read_only": True,
                "live_execution_enabled": False,
                "orders_submitted": 0,
            }

        stress = PortfolioHistoricalStress.analyze(
            snapshot,
            instruments,
            quotes,
            selected_candles,
            timeframe=timeframe,
            min_scenarios=min_stress_scenarios,
            max_capture_age_seconds=max_capture_age_seconds,
        )
        result["statistical_correlation"] = correlation
        result["historical_stress"] = stress
        result["market_risk_diagnostics"] = {
            "status": (
                "complete_diagnostic_only"
                if correlation.get("status") == "calculated_diagnostic_only"
                and stress.get("status") == "calculated_historical_diagnostic_only"
                else "partially_available_or_blocked"
            ),
            "components": {
                "native_currency_exposure": result.get("exposure_complete") is True,
                "gross_currency_concentration": result.get("currency_concentration", {}).get("concentration_complete") is True,
                "statistical_correlation": correlation.get("status") == "calculated_diagnostic_only",
                "historical_stress": stress.get("status") == "calculated_historical_diagnostic_only",
            },
            "not_a_trade_approval": True,
        }
        result["approval_ready"] = False
        result["live_execution_enabled"] = False
        result["orders_submitted"] = 0
        return result
