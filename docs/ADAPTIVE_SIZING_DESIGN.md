# Olympus Adaptive Position Sizing — Phase 1

## Purpose

Introduce a deterministic, testable position-sizing layer that adapts a
candidate trade's *risk budget* to signal confidence, volatility and remaining
portfolio risk capacity. This is a research/paper primitive only.

## Decision policy

1. Reject malformed/non-finite inputs.
2. Reject confidence below the configured research threshold.
3. Scale the base per-trade risk by the confidence score.
4. Reduce that budget further when observed volatility exceeds the calibrated
   target volatility.
5. Cap the result by remaining portfolio open-risk capacity.
6. Delegate final lot calculation to the existing broker-tick-aware
   `core.risk.size_position` function, which rounds volume down to the broker
   step and rejects a minimum lot that would breach the budget.

The effective risk fraction is:

```text
confidence_factor = confidence_score
volatility_factor = min(1, target_volatility_ratio / observed_volatility_ratio)
remaining_capacity = max_open_risk_fraction - open_risk_fraction

effective_risk_fraction = min(
    base_risk_fraction * confidence_factor * volatility_factor,
    remaining_capacity,
    base_risk_fraction
)
```

## Non-negotiable constraints

- Base risk cannot exceed 1% of current equity.
- Aggregate open risk cannot exceed the configured 3% ceiling.
- Lower volatility and higher confidence never increase risk above the base
  per-trade budget; they only prevent unnecessary reductions.
- Prior trade outcomes, losses, wins, streaks and recovery targets are not
  sizing inputs. No martingale, grid recovery or averaging-down logic.
- No stop, no sizing. The caller must supply a valid stop price.
- The module does not connect to MT5, submit orders, change stops or manage
  positions.

## Known limitations / next validation

- Confidence must be calibrated out-of-sample; a model's raw self-reported
  confidence is not automatically a probability.
- Volatility ratios require a documented instrument/timeframe-specific target.
- Broker tick value, contract specification, commissions, spread and slippage
  must be refreshed from the same Exness account/symbol used for execution.
- Correlated positions require portfolio-level risk aggregation; the scalar
  open-risk input must come from verified portfolio evidence.
- Validate using walk-forward tests, realistic costs, stress scenarios and
  paper forward testing before considering any execution integration.
