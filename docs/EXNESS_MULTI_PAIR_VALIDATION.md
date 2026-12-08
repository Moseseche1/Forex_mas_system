# Exness multi-pair data validation

Run this on the Windows workstation that hosts the intended Exness desktop MT5 terminal. Sign in to the intended demo account first, open the terminal, and confirm it is connected.

From the repository root:

```powershell
python -m pip install MetaTrader5
python scripts/validate_exness_multi_pair.py
```

The default run checks the seven major FX pairs (EUR/USD, GBP/USD, USD/JPY, USD/CHF, USD/CAD, AUD/USD and NZD/USD), preserving the exact broker symbol names discovered from MT5 currency metadata. This means broker suffixes such as `m` are not guessed or stripped.

The default run requests 2,000 completed candles for M5, M15, H1 and H4. It excludes the currently forming candle by requesting MT5 position 1. You can change the history size and timeframes:

```powershell
python scripts/validate_exness_multi_pair.py --count 3000 --timeframes M5,M15,H1,H4
```

The report is written to `reports/exness_multi_pair_validation.json`. Keep this generated report local; do not commit account identifiers, credentials, or private terminal information.

## Interpreting the result

- **PASS** means the tested instrument metadata, quote checks and requested candle checks passed.
- **WARN** means data was returned but a freshness guide was not met. A closed market, weekend or broker session break can cause this; investigate before using the data.
- **FAIL** means a required check failed, a major pair was not found, or the requested history was not returned.

The script reports candle gaps but does not automatically treat every gap as corruption because market closures and weekend/session boundaries are normal. Review gap timestamps and market sessions before deciding whether a history series is suitable for statistical work.

This is a read-only data-quality check. It does not authenticate to the broker, select symbols, read or alter positions, submit orders, or enable live trading. A PASS is not a strategy validation, a trading approval, or evidence of profitability. It does not replace longer history checks, account/portfolio reconciliation, demo forward testing, or independent review.
