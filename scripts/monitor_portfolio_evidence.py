"""Continuously record read-only MT5 equity observations for risk monitoring.

Run on the Windows workstation while the intended MT5 terminal is connected:
    python -m scripts.monitor_portfolio_evidence --interval-seconds 60

This records Olympus observations only. It does not reconstruct broker history,
authorize trades, or submit orders.
"""
from __future__ import annotations

import argparse
import json
import time

from services.mt5_portfolio import MT5PortfolioProvider


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval-seconds", type=float, default=60.0)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Stop after this many samples; 0 runs until interrupted.")
    parser.add_argument("--once", action="store_true",
                        help="Record one observation and exit.")
    args = parser.parse_args()
    if args.interval_seconds < 15:
        parser.error("--interval-seconds must be at least 15")
    if args.max_samples < 0:
        parser.error("--max-samples cannot be negative")

    provider = MT5PortfolioProvider()
    count = 0
    try:
        while True:
            snapshot = provider.snapshot()
            history = snapshot["drawdown_history"]
            report = {
                "sample": count + 1,
                "source_timestamp": snapshot["source_timestamp"],
                "terminal_connected": snapshot["terminal"]["connected"],
                "account_currency": snapshot["account"]["currency"],
                "position_risk_complete": snapshot["position_risk_complete"],
                "open_positions_count": snapshot["open_positions_count"],
                "daily_observation_coverage": history["daily_observation_coverage"],
                "weekly_observation_coverage": history["weekly_observation_coverage"],
                "portfolio_evidence_verified": False,
                "history_scope": "olympus_observed_samples_only",
                "live_execution_enabled": False,
                "orders_submitted": 0,
            }
            print(json.dumps(report, sort_keys=True), flush=True)
            count += 1
            if args.once or (args.max_samples and count >= args.max_samples):
                return 0
            time.sleep(args.interval_seconds)
    except KeyboardInterrupt:
        print(json.dumps({
            "status": "stopped_by_operator",
            "samples_recorded": count,
            "portfolio_evidence_verified": False,
            "live_execution_enabled": False,
            "orders_submitted": 0,
        }), flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
