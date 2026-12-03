# Broker-Native Currency Conversion — Phase 5

Converts signed native-currency exposures into the account currency using exact broker instrument metadata and fresh local MT5 quotes. It is a valuation diagnostic, not stop-loss risk, margin, or execution approval.

## Inputs
- Currency exposures (currency and signed net units) from PortfolioIntelligence
- Exact instrument metadata: currency_base, currency_profit and research_eligible
- Exact-symbol MT5 quote records: bid, ask, quote_age_seconds, is_fresh and source
- Account currency from the MT5 snapshot; never assumed

## Conservative price-side rules
- Positive asset: base-to-quote uses bid; quote-to-base uses inverse ask.
- Negative liability: base-to-quote uses ask; quote-to-base uses inverse bid.

Paths are limited to three FX legs by default. Only a unique shortest path is accepted; ambiguous shortest paths, cycles, stale or non-native quotes, missing paths and ineligible instruments fail closed. No synthetic or cross-broker prices are used.

## Limits
Converted net and gross amounts are emitted only when every supplied exposure converts. Converted exposure is not stop risk, margin, or an approval signal. Shared-currency overlap is not statistical correlation. No covariance, VaR, expected shortfall or trade permission is calculated.

Pure calculation only; no MT5 calls or broker actions. Research-only; live_execution_enabled=false; orders_submitted=0.
