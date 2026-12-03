# Statistical return correlation — Phase 8

## Purpose
Add a statistical diagnostic alongside (not instead of) structural shared-currency overlap and gross currency concentration. The module estimates how two exact Exness broker symbols' observed close-to-close returns moved together over a synchronized sample. It is not a trade signal or execution approval.

## Input contract
- Inputs are completed-candle payloads from `MT5MarketDataProvider.candles` on the local Exness MT5 terminal.
- All symbols in one analysis must use the exact same timeframe.
- Payloads must identify `source=metatrader5_local_terminal`, `closed_candles_only=true`, acceptable candle quality, and a recent capture timestamp.
- Symbols and broker suffixes are preserved exactly. OANDA or other external feeds are rejected.
- The default maximum capture age is five minutes. This checks that the data retrieval itself is recent; it does not claim that a market must have printed a new candle during a market closure.

## Method
- Transform close prices into natural-log close-to-close returns: `ln(close_t / close_(t-1))`.
- Use Pearson correlation over the latest configurable rolling window (default 200 synchronized returns; minimum 100).
- A return is usable only when its two candle endpoints are exactly one timeframe interval apart.
- Pairwise samples are aligned by the exact start/end timestamps of each adjacent candle interval. Missing bars are never forward-filled, interpolated, or converted into zero returns.
- The output includes aligned sample count, selected sample count, last aligned timestamp, and (when enough history exists) a preceding-window correlation and absolute change. Window change is descriptive, not a calibrated stability score.
- A pair with too few aligned samples or zero return variance is unavailable (`null`), never a fabricated zero correlation.

## Interpretation and limitations
- Correlation is a historical linear association, not causation, a forecast, or a guarantee that positions will diversify or lose together.
- Pearson correlation can miss nonlinear dependence, tail dependence, regime changes, and lead/lag relationships.
- Correlation estimates are sensitive to timeframe, window length, market regime, spread, and data quality. This phase does not calculate covariance, portfolio VaR, expected shortfall, or stop-loss risk.
- Shared-currency overlap remains a separate structural diagnostic; neither measure replaces the other.
- The default 100-return minimum is an engineering floor for emitting a diagnostic, not a claim of statistical certainty.

## Safety
Pure calculations only. No MT5 calls, login, symbol selection, order submission, modification, closure, or deletion. Results always carry `approval_ready=false`, `live_execution_enabled=false`, and `orders_submitted=0`. Correlation does not alter risk limits or authorize trading. Real terminal validation remains outstanding.
