# Supervisor portfolio market-risk review

## Purpose

The supervisor can now consume the `market_risk_diagnostics` bundle returned by
`PortfolioIntelligence.analyze_with_market_risk(...)`. This connects the existing
portfolio diagnostics to the supervised research cycle without creating a broker
execution path.

## Input contract

Pass the bundle's `market_risk_diagnostics` object to
`OlympusSupervisor.run_cycle(..., market_risk_diagnostics=...)`. The supervisor
requires all four component flags to be true and the bundle status to be
`complete_diagnostic_only`:

- native currency exposure
- gross currency concentration
- statistical return correlation
- synchronized historical stress

If a supplied bundle is missing, partial, or blocked, the cycle returns
`hold_for_review` and `no_trade` before calling the model router. The response
identifies incomplete components. This is an operational review hold, not a claim
that a specific market-risk threshold has been breached.

## Decision boundaries

- Existing hard risk controls remain first-class and override complete diagnostics:
  risk per trade (maximum 1%), daily drawdown (3%), weekly drawdown (5%), aggregate
  open risk (3%), spread (3 pips), fresh market data, verified portfolio evidence,
  and kill-switch state.
- A complete diagnostic bundle does not bypass those checks or model consensus.
- Correlation, concentration and historical stress remain descriptive. This phase
  deliberately introduces no universal correlation, HHI, or stress-loss threshold.
- A complete bundle is marked `review_required=true`; operator review remains
  necessary before any later phase can consider execution.
- Omitting the optional diagnostics parameter preserves the existing supervised
  research behavior during staged integration.

## Safety

This change adds no MT5 order methods, broker adapter, live mode, or execution
permission. Every new review result states `approval_ready=false`,
`live_execution_enabled=false`, and `orders_submitted=0`. The supervisor remains
a research-only orchestrator.
