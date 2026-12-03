# Portfolio Intelligence — Phase 4

## Purpose
Aggregate currency legs and existing stop-based portfolio risk from a read-only MT5 snapshot. This layer is diagnostic and fail-closed; it does not submit, modify or close trades.

## Currency exposure
For a broker symbol with base currency B, quote currency Q, contract size C, lot volume V, entry price P and signed direction D (+1 buy, -1 sell):
- Base exposure = D × V × C units of B
- Quote exposure = -D × V × C × P units of Q

These are native currency units. They cannot be added across currencies or interpreted as account-currency risk. A later conversion layer must use fresh, broker-native conversion quotes and explicit path/side rules before presenting account-currency notionals.

## Correlation and concentration
The first diagnostic flags positions sharing currencies. This is a structural overlap warning, not a statistical correlation estimate. It does not claim that shared currency exposure guarantees correlated returns.

## Risk gate
The calculator consumes stop-based open risk already calculated by the MT5 portfolio reader. Missing/invalid stops, incomplete risk calculation, risk above the configured 3% aggregate cap, missing account data, or unverified portfolio provenance blocks approval. The current portfolio provider deliberately marks provenance unverified until continuous period accounting and broker reconciliation are validated, so this diagnostic cannot authorize trades.

## Safety boundary
- Pure calculation over supplied snapshots and instrument metadata
- No MT5 calls and no broker execution methods
- No conversion across currencies without verified quotes
- No martingale, recovery sizing or risk escalation
- `live_execution_enabled=false`; `orders_submitted=0`


## Integrated account-currency diagnostic — Phase 6
Call PortfolioIntelligence.analyze_with_conversion(snapshot, instruments, quotes) to attach a conversion result to the native portfolio diagnostic. Quotes must be keyed by exact broker symbol and originate from MT5MarketDataProvider.quote. The integration refuses conversion when any native position exposure is incomplete. Stale, missing, ineligible or non-MT5 conversion quotes block converted totals.

A complete conversion is labelled complete_diagnostic_only. It does not change approval_ready, portfolio provenance, or risk status. The conversion is a valuation of signed currency exposure, not stop-loss risk or margin.


## Gross currency concentration — Phase 7
The portfolio analyzer now tracks gross currency units by summing the absolute currency legs of every valid open position before netting. This preserves gross exposure when long and short positions offset in the net view.

Call PortfolioIntelligence.analyze_with_concentration(snapshot, instruments, quotes) for an account-currency concentration diagnostic. It converts each currency's gross native units using fresh, exact-symbol MT5 quotes, then reports currency shares, the Herfindahl-Hirschman Index (HHI), effective currency count, and largest currency share. Any incomplete native exposure or missing/stale conversion path blocks the concentration result.

HHI is descriptive only. No universal risk threshold is imposed here. The diagnostic does not estimate statistical correlation, covariance, VaR, expected shortfall, stop-loss risk, or margin. It never changes approval_ready and never authorizes trading.



## Unified market-risk diagnostics — Phase 10
Call `PortfolioIntelligence.analyze_with_market_risk(snapshot, instruments, quotes, candles_by_symbol, timeframe=...)` to assemble native exposure, gross currency concentration, statistical return correlation, and synchronized historical stress results in one response.

The method preserves each component's own status and blocked reasons. Correlation and stress use only exact held-position symbols and completed local MT5 candles. Missing inputs produce partial/blocked diagnostics rather than an assumed zero risk. A complete diagnostic bundle is still not approval to trade; portfolio provenance remains an independent gate and all execution flags remain disabled.


## Supervisor integration — Phase 11

The supervisor accepts an optional `portfolio_market_risk` diagnostic bundle from
`PortfolioIntelligence.analyze_with_market_risk(...)`. When supplied, it checks
that native exposure, gross concentration, statistical correlation, and historical
stress are all explicitly complete. Missing or incomplete components produce
`hold_for_review` and prevent specialist/model calls for that cycle.

A complete bundle is classified as `diagnostics_complete_reviewable`. The
supervisor records the available correlation-pair count, absolute correlation
observations, and worst historical stress result for operator interpretation.
It deliberately applies no universal correlation or stress threshold: those
statistics depend on instrument mix, timeframe, sample window, and account context.

This is an additional review layer, not a replacement for the existing hard
risk controls. Daily and weekly drawdown, per-trade risk, aggregate open risk,
spread, fresh market data, verified portfolio provenance, and the kill switch
remain independent gates and always take precedence. A complete diagnostic
bundle never sets `approval_ready`, never authorizes a trade, and never enables
broker execution. Legacy supervisor callers that do not supply the optional
bundle retain their existing behavior; production wiring must provide the
diagnostic bundle before relying on this additional gate.

All supervisor responses preserve `live_execution_enabled=false` and
`orders_submitted=0`. No MT5 order methods or execution adapter are introduced.
