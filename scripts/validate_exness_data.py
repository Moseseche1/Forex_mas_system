"""Repeatable, read-only Exness MT5 market-data validation.

Run on the Windows workstation with the official MT5 terminal open and logged in.
This command never sends, modifies, or closes broker orders.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

# Direct script execution puts scripts/ rather than the repository root on
# sys.path. Add the project root so services.* imports work from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.mt5_instrument_intelligence import (
    InstrumentIntelligenceUnavailable,
    MT5InstrumentIntelligence,
)
from services.mt5_market_data import MT5MarketDataProvider, MT5MarketDataUnavailable


TIMEFRAME_SECONDS = {
    "M1": 60, "M5": 300, "M15": 900, "M30": 1800,
    "H1": 3600, "H4": 14400, "D1": 86400,
}


def _check(checks: list[dict], name: str, passed: bool, detail: str) -> None:
    checks.append({
        "name": name,
        "status": "PASS" if passed else "FAIL",
        "detail": detail,
    })


def validate_symbol(
    symbol: str,
    *,
    instrument_provider,
    market_data_provider,
    timeframes: tuple[str, ...],
    max_spread_pips: float = 3.0,
    max_quote_age_seconds: float = 15.0,
    candle_age_intervals: float = 2.5,
    minimum_candles: int = 10,
    now: datetime | None = None,
) -> dict:
    """Validate broker metadata, a live quote, and completed candles."""
    now = now or datetime.now(timezone.utc)
    checks: list[dict] = []
    result: dict = {"symbol": symbol, "timeframes": {}, "checks": checks}

    try:
        instrument = instrument_provider.inspect_symbol(symbol)
        broker = str(instrument.get("broker_company", "") or "")
        # Instrument inspection returns no broker_company field; the provider's
        # discovery snapshot is the authoritative broker identity check.
        _check(checks, "instrument_metadata", bool(instrument.get("research_eligible")),
               "; ".join(instrument.get("validation_errors", [])) or "Broker contract metadata is complete")
        _check(checks, "instrument_quote", instrument.get("bid", 0) > 0 and instrument.get("ask", 0) >= instrument.get("bid", 0),
               "Instrument quote fields are positive and non-crossed")
        spread = instrument.get("spread_pips")
        _check(checks, "spread_limit", isinstance(spread, (int, float)) and spread <= max_spread_pips,
               f"Spread {spread!r} pips; configured maximum {max_spread_pips:.2f}")
        if broker:
            result["broker_company"] = broker
    except (InstrumentIntelligenceUnavailable, ValueError, TypeError, AttributeError) as exc:
        _check(checks, "instrument_metadata", False, str(exc))
        result["status"] = "FAIL"
        result["live_execution_enabled"] = False
        result["orders_submitted"] = 0
        return result

    try:
        quote = market_data_provider.quote(symbol)
        quote_age = quote.get("quote_age_seconds")
        quote_ok = (
            quote.get("symbol") == symbol
            and quote.get("source") == "metatrader5_local_terminal"
            and quote.get("is_fresh") is True
            and isinstance(quote_age, (int, float))
            and 0 <= quote_age <= max_quote_age_seconds
            and quote.get("bid", 0) > 0
            and quote.get("ask", 0) >= quote.get("bid", 0)
        )
        _check(checks, "live_quote_freshness", quote_ok,
               f"Quote age {quote_age!r}s; maximum {max_quote_age_seconds:.1f}s")
        result["quote"] = {
            key: quote.get(key) for key in
            ("bid", "ask", "mid", "spread_price", "timestamp", "quote_age_seconds", "broker_server")
        }
    except (MT5MarketDataUnavailable, ValueError, TypeError, AttributeError) as exc:
        _check(checks, "live_quote_freshness", False, str(exc))

    for timeframe in timeframes:
        tf_checks: list[dict] = []
        try:
            candles = market_data_provider.candles(symbol, timeframe, max(minimum_candles, 10))
            bars = candles.get("bars", [])
            count_ok = len(bars) >= minimum_candles
            errors = candles.get("validation_errors", [])
            integrity_ok = not errors and candles.get("data_quality") in ("valid", "valid_with_time_gaps")
            last_ts = bars[-1].get("time_unix") if bars else None
            age = (now.timestamp() - last_ts) if isinstance(last_ts, (int, float)) else None
            max_age = TIMEFRAME_SECONDS[timeframe] * candle_age_intervals
            age_ok = isinstance(age, (int, float)) and 0 <= age <= max_age
            _check(tf_checks, "minimum_completed_candles", count_ok,
                   f"Received {len(bars)}; minimum {minimum_candles}")
            _check(tf_checks, "candle_integrity", integrity_ok,
                   "No malformed OHLC, duplicate, or ordering errors" if integrity_ok else f"Validation errors: {errors}")
            _check(tf_checks, "latest_closed_candle_freshness", age_ok,
                   f"Latest completed candle age {age!r}s; maximum {max_age:.0f}s")
            # A time gap is reported separately because weekends and market
            # closures can create legitimate gaps; it is not silently filled.
            result["timeframes"][timeframe] = {
                "status": "PASS" if all(c["status"] == "PASS" for c in tf_checks) else "FAIL",
                "returned_count": candles.get("returned_count"),
                "gap_count": candles.get("gap_count"),
                "latest_candle_timestamp": bars[-1].get("timestamp") if bars else None,
                "checks": tf_checks,
            }
        except (MT5MarketDataUnavailable, ValueError, TypeError, KeyError, AttributeError) as exc:
            tf_checks.append({"name": "candle_retrieval", "status": "FAIL", "detail": str(exc)})
            result["timeframes"][timeframe] = {"status": "FAIL", "checks": tf_checks}

    all_pass = all(c["status"] == "PASS" for c in checks) and all(
        item["status"] == "PASS" for item in result["timeframes"].values()
    )
    result["status"] = "PASS" if all_pass else "FAIL"
    result["live_execution_enabled"] = False
    result["orders_submitted"] = 0
    return result


def run_validation(
    symbols: tuple[str, ...],
    timeframes: tuple[str, ...],
    *,
    instrument_provider=None,
    market_data_provider=None,
    max_spread_pips: float = 3.0,
    max_quote_age_seconds: float = 15.0,
    candle_age_intervals: float = 2.5,
    minimum_candles: int = 10,
) -> dict:
    """Run a deterministic validation pass and return a JSON-safe report."""
    instrument_provider = instrument_provider or MT5InstrumentIntelligence(
        max_quote_age_seconds=max_quote_age_seconds
    )
    market_data_provider = market_data_provider or MT5MarketDataProvider(
        max_quote_age_seconds=max_quote_age_seconds
    )
    started = datetime.now(timezone.utc)
    results = [
        validate_symbol(
            symbol,
            instrument_provider=instrument_provider,
            market_data_provider=market_data_provider,
            timeframes=timeframes,
            max_spread_pips=max_spread_pips,
            max_quote_age_seconds=max_quote_age_seconds,
            candle_age_intervals=candle_age_intervals,
            minimum_candles=minimum_candles,
        )
        for symbol in symbols
    ]
    passed = bool(results) and all(item["status"] == "PASS" for item in results)
    return {
        "report_version": 1,
        "started_at": started.isoformat(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "provider": "metatrader5_local_terminal",
        "symbols": list(symbols),
        "timeframes": list(timeframes),
        "status": "PASS" if passed else "FAIL",
        "summary": {
            "symbols_checked": len(results),
            "symbols_passed": sum(item["status"] == "PASS" for item in results),
            "symbols_failed": sum(item["status"] != "PASS" for item in results),
        },
        "results": results,
        "research_only": True,
        "live_execution_enabled": False,
        "orders_submitted": 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run read-only Exness MT5 data validation")
    parser.add_argument("--symbols", default="EURUSDm", help="Comma-separated exact broker symbols")
    parser.add_argument("--timeframes", default="M1,M5,M15,H1", help="Comma-separated MT5 timeframes")
    parser.add_argument("--max-spread-pips", type=float, default=3.0)
    parser.add_argument("--max-quote-age-seconds", type=float, default=15.0)
    parser.add_argument("--candle-age-intervals", type=float, default=2.5)
    parser.add_argument("--minimum-candles", type=int, default=10)
    parser.add_argument("--output", default="reports/exness_data_validation.json")
    args = parser.parse_args(argv)

    symbols = tuple(item.strip() for item in args.symbols.split(",") if item.strip())
    timeframes = tuple(item.strip().upper() for item in args.timeframes.split(",") if item.strip())
    if not symbols or not timeframes or any(tf not in TIMEFRAME_SECONDS for tf in timeframes):
        parser.error("Provide symbols and supported timeframes: " + ", ".join(TIMEFRAME_SECONDS))
    if args.max_spread_pips <= 0 or args.max_quote_age_seconds <= 0 or args.candle_age_intervals <= 0 or args.minimum_candles < 10:
        parser.error("Thresholds must be positive and minimum-candles must be at least 10")

    try:
        report = run_validation(
            symbols, timeframes,
            max_spread_pips=args.max_spread_pips,
            max_quote_age_seconds=args.max_quote_age_seconds,
            candle_age_intervals=args.candle_age_intervals,
            minimum_candles=args.minimum_candles,
        )
    except Exception as exc:  # CLI must always return an actionable failure report.
        report = {
            "report_version": 1,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "status": "FAIL",
            "fatal_error": f"{type(exc).__name__}: {exc}",
            "research_only": True,
            "live_execution_enabled": False,
            "orders_submitted": 0,
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"EXNESS DATA VALIDATION: {report['status']}")
    print(f"JSON report: {output.resolve()}")
    for item in report.get("results", []):
        print(f"  {item['symbol']}: {item['status']}")
        for timeframe, details in item.get("timeframes", {}).items():
            print(f"    {timeframe}: {details['status']} ({details.get('returned_count', 0)} candles)")
    print("Research only; live execution disabled; orders submitted: 0.")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
