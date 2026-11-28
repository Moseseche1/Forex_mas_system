# Multi-timeframe market intelligence (research-only)

## Frozen inputs
The research configuration is EURUSD and GBPUSD. H4 classifies broad regime, H1 provides directional bias, and M15 is the decision/entry research timeframe.

## Data contract
- Candle timestamps are UTC-aware ISO-8601 **open times**.
- Only completed candles are accepted from the provider.
- An H1/H4 candle is joined to an M15 decision only after its full interval has elapsed. No future or still-forming higher-timeframe candle may influence a decision.
- Missing higher-timeframe history yields no snapshot. The system must not fill gaps with synthetic prices.
- Validate OHLC geometry, finite positive prices, and strictly increasing timestamps.
- Store provider, retrieval time, source timestamp, symbol and timeframe alongside any persisted research dataset.

## Features and interpretation
The initial feature layer computes EMA and ATR on H1/H4, derives an H1 directional bias, and labels agreement between H1/H4 as a simple trend regime. This is a baseline feature, not a calibrated predictive model. Mixed direction is labelled transition/mixed; insufficient warm-up history is not tradeable.

## Next validation work
Add provider-specific MT5 candle ingestion, quote freshness/spread gates, economic-calendar event windows, gap detection and persisted dataset snapshots. Backtests must use chronological splits and realistic costs. No signals in this layer authorize execution; paper research only.
