"""Read-only multi-pair Exness MT5 data validation.

Run from the repository root on the Windows machine with the intended Exness
MT5 desktop terminal open and logged in:

    python scripts/validate_exness_multi_pair.py
    python scripts/validate_exness_multi_pair.py --count 2000 --timeframes M5,M15,H1,H4

This script never logs in, selects symbols, or sends/modifies/closes orders.
It preserves exact broker symbol names (including suffixes such as EURUSDm).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from math import isfinite

MAJOR_PAIRS = {
    ("EUR", "USD"), ("GBP", "USD"), ("USD", "JPY"),
    ("USD", "CHF"), ("USD", "CAD"), ("AUD", "USD"),
    ("NZD", "USD"),
}
TIMEFRAMES = {
    "M1": ("TIMEFRAME_M1", 60),
    "M5": ("TIMEFRAME_M5", 300),
    "M15": ("TIMEFRAME_M15", 900),
    "M30": ("TIMEFRAME_M30", 1800),
    "H1": ("TIMEFRAME_H1", 3600),
    "H4": ("TIMEFRAME_H4", 14400),
}


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def check(name, passed, detail, severity="error"):
    return {"name": name, "status": "PASS" if passed else (
        "WARN" if severity == "warning" else "FAIL"
    ), "detail": detail}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=2000,
                        help="closed candles requested per symbol/timeframe (100-5000)")
    parser.add_argument("--timeframes", default="M5,M15,H1,H4",
                        help="comma-separated MT5 timeframes")
    parser.add_argument("--max-spread-pips", type=float, default=3.0)
    parser.add_argument("--max-quote-age", type=float, default=15.0)
    parser.add_argument("--output", default="reports/exness_multi_pair_validation.json")
    args = parser.parse_args()

    if not 100 <= args.count <= 5000:
        parser.error("--count must be between 100 and 5000")
    if args.max_spread_pips <= 0 or args.max_quote_age <= 0:
        parser.error("spread and quote-age limits must be positive")
    requested_tfs = [item.strip().upper() for item in args.timeframes.split(",") if item.strip()]
    if not requested_tfs or any(item not in TIMEFRAMES for item in requested_tfs):
        parser.error("unsupported timeframe; choose from " + ", ".join(TIMEFRAMES))

    if sys.platform != "win32":
        print("FAIL: this validator requires Windows and the official MetaTrader5 package")
        return 2
    try:
        import MetaTrader5 as mt5
    except ImportError:
        print("FAIL: install the official package with: python -m pip install MetaTrader5")
        return 2

    report = {
        "schema_version": 1,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "provider": "metatrader5_local_terminal",
        "scope": "major FX pairs only",
        "requested_timeframes": requested_tfs,
        "requested_closed_candles_per_timeframe": args.count,
        "max_spread_pips": args.max_spread_pips,
        "max_quote_age_seconds": args.max_quote_age,
        "results": [],
        "live_execution_enabled": False,
        "orders_submitted": 0,
        "read_only": True,
    }

    if not mt5.initialize():
        report["status"] = "FAIL"
        report["initialization_error"] = str(mt5.last_error())
        print("MT5 INITIALIZATION FAILED:", mt5.last_error())
        return write_report(report, args.output, 2)

    try:
        terminal = mt5.terminal_info()
        if terminal is None or not bool(getattr(terminal, "connected", False)):
            report["status"] = "FAIL"
            report["terminal_error"] = "MT5 terminal is not connected to broker"
            return write_report(report, args.output, 2)

        report["broker_company"] = str(getattr(terminal, "company", "") or "")
        report["broker_server"] = str(getattr(terminal, "name", "") or "")
        report["terminal_connected"] = True
        report["terminal_trade_allowed"] = bool(getattr(terminal, "trade_allowed", False))
        catalogue = mt5.symbols_get()
        if catalogue is None:
            report["status"] = "FAIL"
            report["catalogue_error"] = str(mt5.last_error())
            return write_report(report, args.output, 2)

        selected = {}
        for info in catalogue:
            base = str(getattr(info, "currency_base", "") or "").upper()
            quote = str(getattr(info, "currency_profit", "") or "").upper()
            if (base, quote) in MAJOR_PAIRS:
                selected[(base, quote)] = info
        missing = sorted("/".join(pair) for pair in MAJOR_PAIRS if pair not in selected)
        report["missing_major_pairs"] = missing
        now = datetime.now(timezone.utc)

        for pair in sorted(MAJOR_PAIRS):
            info = selected.get(pair)
            if info is None:
                report["results"].append({
                    "pair": "/".join(pair), "status": "FAIL",
                    "checks": [check("instrument_discovery", False, "Pair not found in broker FX catalogue")],
                })
                continue

            symbol = str(getattr(info, "name", "") or "")
            digits = getattr(info, "digits", None)
            point = number(getattr(info, "point", None))
            pip_size = point * 10 if digits in (3, 5) and point else point
            tick = mt5.symbol_info_tick(symbol)
            retrieved = datetime.now(timezone.utc)
            bid = number(getattr(tick, "bid", None)) if tick is not None else None
            ask = number(getattr(tick, "ask", None)) if tick is not None else None
            tick_ms = getattr(tick, "time_msc", None) if tick is not None else None
            if not tick_ms and tick is not None:
                tick_seconds = number(getattr(tick, "time", None))
                tick_ms = tick_seconds * 1000 if tick_seconds else None
            quote_age = None
            spread_pips = None
            if tick_ms and bid and ask is not None and pip_size and pip_size > 0:
                quote_time = datetime.fromtimestamp(float(tick_ms) / 1000, tz=timezone.utc)
                quote_age = (retrieved - quote_time).total_seconds()
                spread_pips = (ask - bid) / pip_size

            checks = [
                check("instrument_metadata", bool(symbol and pair[0] == str(getattr(info, "currency_base", "")).upper()
                      and pair[1] == str(getattr(info, "currency_profit", "")).upper()),
                      f"Exact broker symbol {symbol}; base={pair[0]}, quote={pair[1]}"),
                check("quote_validity", bid is not None and ask is not None and bid > 0 and ask >= bid,
                      f"bid={bid}, ask={ask}"),
                check("quote_freshness", quote_age is not None and 0 <= quote_age <= args.max_quote_age,
                      f"quote age={round(quote_age, 3) if quote_age is not None else 'unavailable'}s; limit={args.max_quote_age}s",
                      severity="warning"),
                check("spread_limit", spread_pips is not None and 0 <= spread_pips <= args.max_spread_pips,
                      f"spread={round(spread_pips, 3) if spread_pips is not None else 'unavailable'} pips; limit={args.max_spread_pips}"),
            ]
            tf_results = {}
            for tf in requested_tfs:
                constant_name, interval = TIMEFRAMES[tf]
                constant = getattr(mt5, constant_name, None)
                raw = mt5.copy_rates_from_pos(symbol, constant, 1, args.count) if constant is not None else None
                tf_checks = []
                if raw is None or len(raw) == 0:
                    tf_checks.append(check("history_available", False, f"No {tf} completed candles returned"))
                    tf_results[tf] = {"status": "FAIL", "checks": tf_checks, "returned_count": 0}
                    continue

                stamps = []
                invalid = []
                for row in raw:
                    try:
                        ts = int(row["time"])
                        o, h, low, close = (number(row[key]) for key in ("open", "high", "low", "close"))
                        volume = number(row["tick_volume"])
                    except (KeyError, TypeError, ValueError, IndexError):
                        invalid.append("malformed_record")
                        continue
                    if ts <= 0 or any(v is None or v <= 0 for v in (o, h, low, close)):
                        invalid.append("invalid_ohlc_or_timestamp")
                        continue
                    if h < max(o, close) or low > min(o, close) or h < low:
                        invalid.append("invalid_ohlc_range")
                    if volume is None or volume < 0:
                        invalid.append("invalid_tick_volume")
                    stamps.append(ts)

                ordered = sorted(set(stamps))
                duplicates = len(stamps) != len(set(stamps))
                out_of_order = stamps != sorted(stamps)
                gaps = sum(1 for left, right in zip(ordered, ordered[1:])
                           if right - left > interval * 1.5)
                latest_age = (datetime.now(timezone.utc).timestamp() - ordered[-1]) if ordered else None
                tf_checks.extend([
                    check("minimum_history", len(raw) >= args.count,
                          f"Received {len(raw)}; requested {args.count}"),
                    check("candle_integrity", not invalid and not duplicates and not out_of_order,
                          f"invalid={sorted(set(invalid))}; duplicates={duplicates}; out_of_order={out_of_order}"),
                    check("latest_closed_candle", latest_age is not None and 0 <= latest_age <= interval * 3,
                          f"latest closed candle age={round(latest_age, 1) if latest_age is not None else 'unavailable'}s; freshness guide={interval * 3}s",
                          severity="warning"),
                ])
                tf_results[tf] = {
                    "status": "FAIL" if any(c["status"] == "FAIL" for c in tf_checks)
                              else "WARN" if any(c["status"] == "WARN" for c in tf_checks)
                              else "PASS",
                    "returned_count": len(raw),
                    "gap_count": gaps,
                    "latest_candle_utc": datetime.fromtimestamp(ordered[-1], tz=timezone.utc).isoformat() if ordered else None,
                    "checks": tf_checks,
                    "note": "Gap count is descriptive; weekend/session closures are not automatically treated as data corruption.",
                }

            symbol_statuses = [c["status"] for c in checks] + [v["status"] for v in tf_results.values()]
            status = "FAIL" if "FAIL" in symbol_statuses else "WARN" if "WARN" in symbol_statuses else "PASS"
            report["results"].append({
                "pair": "/".join(pair), "symbol": symbol, "status": status,
                "quote": {"bid": bid, "ask": ask, "spread_pips": spread_pips,
                          "quote_age_seconds": round(quote_age, 3) if quote_age is not None else None},
                "checks": checks, "timeframes": tf_results,
            })

    finally:
        mt5.shutdown()

    statuses = [item["status"] for item in report["results"]]
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["summary"] = {
        "pairs_expected": len(MAJOR_PAIRS),
        "pairs_checked": len(report["results"]),
        "pairs_passed": sum(s == "PASS" for s in statuses),
        "pairs_warned": sum(s == "WARN" for s in statuses),
        "pairs_failed": sum(s == "FAIL" for s in statuses),
    }
    report["status"] = "FAIL" if "FAIL" in statuses or missing else (
        "WARN" if "WARN" in statuses else "PASS"
    )
    return write_report(report, args.output, 1 if report["status"] == "FAIL" else 0)


def write_report(report, output, exit_code):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print("EXNESS MULTI-PAIR VALIDATION:", report.get("status"))
    print("JSON report:", path)
    if report.get("summary"):
        print(json.dumps(report["summary"], indent=2))
    print("Research/read-only only; live execution disabled; orders submitted: 0.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
