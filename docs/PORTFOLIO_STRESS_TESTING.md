# Portfolio historical stress diagnostics — Phase 9

## Purpose
Replay synchronized historical one-bar market moves against the currently supplied open-position snapshot. This extends (but does not replace) native currency exposure, gross currency concentration, and statistical return correlation.

## Inputs and alignment
- Requires the exact open-position snapshot, exact broker symbol metadata, fresh local MT5 bid/ask quotes, and completed local MT5 candles for every held symbol.
- Candle payloads must identify `source=metatrader5_local_terminal`, `closed_candles_only=true`, matching timeframe, valid quality and recent capture timestamp.
- Only adjacent candle pairs separated by exactly one timeframe interval are eligible.
- Scenario intervals are intersected exactly across every distinct held symbol. No forward-fill, interpolation, synthetic bars, or cross-broker prices.
- Default minimum is 100 synchronized one-bar scenarios. Insufficient history blocks the entire output.

## P&L approximation
For each position, signed base units are lots × contract size × direction. The one-bar quote-currency P&L is approximated by signed base units × current quote mid × the historical simple close-to-close return. P&L is aggregated by quote currency and converted to the account currency through the existing conservative broker-native conversion graph (bid/ask-side handling and fresh quote checks).

This is a local linear exposure approximation anchored to current quotes. It does not reproduce historical spreads, swaps, commissions, slippage, margin calls, stop execution, gaps through stops, or changing position sizes. It is not a full tick-by-tick replay.

## Outputs
- Worst and best observed synchronized one-bar historical scenario.
- Median and fifth-percentile scenario P&L.
- Worst observed loss as a fraction of the supplied equity, when equity is valid.
- Scenario count, timeframe, historical interval endpoints and candle quality metadata.

The fifth percentile is a descriptive quantile of this scenario sample, not a formal VaR or expected shortfall estimate. The worst historical scenario is not a maximum-loss bound and does not imply future market limits.

## Interpretation
- This is a historical scenario diagnostic, not a forecast, probability guarantee, or trading signal.
- It is not VaR, expected shortfall, covariance risk, or a complete portfolio stress model.
- Statistical return correlation, structural currency overlap, gross currency concentration, and scenario P&L answer different questions and remain separately labelled.
- The method is sensitive to the selected timeframe and historical sample; a calm sample can understate future extreme moves.

## Safety
Pure calculations over supplied data. No MT5 calls, login, symbol selection, order submission, modification, closure or deletion. Every result has `approval_ready=false`, `live_execution_enabled=false`, and `orders_submitted=0`. It does not change risk limits or portfolio approval. Real Exness Windows terminal reconciliation remains outstanding.
