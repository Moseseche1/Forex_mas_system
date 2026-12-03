# Exness MT5 Market Data — Phase 3

## Purpose
Provide a read-only market-data source from the user's already-connected local Exness MT5 terminal. This is the broker-native feed intended to replace cross-broker assumptions in research workflows.

## Supported data
- Exact broker symbol names, including suffixes such as `EURUSDm`
- Bid, ask, mid, spread, source timestamp and quote age
- Completed OHLCV/tick-volume candles for M1, M5, M15, M30, H1, H4 and D1
- Candle integrity checks: malformed values, OHLC range, ordering, duplicate timestamps and time gaps

## Candle policy
The adapter calls `copy_rates_from_pos(symbol, timeframe, 1, count)`. MT5 position zero is the currently forming candle; starting at position one avoids feeding incomplete bars into strategy research. Time gaps are reported rather than silently filled. Weekend/market-closure gaps can be legitimate, so a gap is a quality annotation and not automatically treated as a missing trading session.

## Safety
- Reads only: terminal status, symbol metadata, ticks and historical rates
- No login, symbol selection, order submission, order modification, close or delete methods
- Stale quotes are returned as not research-eligible
- No synthetic or alternate-broker fallback
- Every result marks `live_execution_enabled=false` and `orders_submitted=0`

## Validation boundary
CI uses fake MT5 responses. It does not prove connectivity to a real Exness account. Windows terminal validation must compare representative symbols/timeframes with the MT5 chart and Market Watch before strategy integration.
