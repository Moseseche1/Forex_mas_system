# Repeatable Exness MT5 data-validation run

## Purpose
Run a repeatable, read-only validation pass against the user's locally connected Exness MT5 desktop terminal. The command produces a timestamped JSON report and a concise console summary. It is a data-quality gate for research, not a trading approval.

## Windows usage
1. Open MetaTrader 5 and sign in to the intended Exness demo account.
2. Keep the terminal running and confirm Market Watch is receiving quotes.
3. Open PowerShell in the repository root and activate the project's virtual environment.
4. Install the pinned project requirements if needed.
5. Run:

```powershell
python -m scripts.validate_exness_data --symbols EURUSDm --timeframes M1,M5,M15,H1
```

To test several exact broker symbols:

```powershell
python -m scripts.validate_exness_data --symbols EURUSDm,GBPUSDm,USDJPYm --timeframes M5,M15,H1
```

The exact suffixes must match the symbols shown by the Exness terminal. Do not assume every account uses the same suffix.

## Report
Default output: `reports/exness_data_validation.json`. The command exits with code 0 only when every requested symbol and timeframe passes; otherwise it exits with code 1. The JSON records checks, thresholds, timestamps, returned candle counts, gap counts, latest completed candle timestamps and failure details.

## Validation rules
- Exact symbol lookup and broker contract metadata must be complete and research-eligible.
- Bid and ask must be positive and non-crossed.
- Spread must not exceed the configured limit (default 3 pips).
- Live quote must be from the local MT5 terminal and no older than 15 seconds by default.
- At least 10 completed candles must be returned per timeframe.
- Candle integrity errors (malformed OHLC, duplicate timestamps, out-of-order data) fail the timeframe.
- The newest completed candle must be within 2.5 timeframe intervals by default. Run during an active market session; market closures can make a freshness check fail.
- Time gaps are reported, not filled. A gap alone is not an integrity error because weekends and market closures can be legitimate.

Thresholds can be changed explicitly with CLI flags. Record the chosen thresholds alongside the report when comparing runs.

## Safety boundary
This validator uses only read-only instrument, quote and candle adapters. It does not log in, select symbols, submit/modify/close/delete orders, or enable live execution. Every report states `live_execution_enabled=false` and `orders_submitted=0`. CI tests use fakes and do not prove real-terminal connectivity. A successful local run must still be reconciled with the Exness Market Watch and chart.
