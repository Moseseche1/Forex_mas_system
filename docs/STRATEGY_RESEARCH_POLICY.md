# Olympus FX strategy and research policy

## Frozen initial configuration

The initial research universe is **EURUSD and GBPUSD only**. The multi-timeframe stack is:
- **H4:** market-regime classification (trend, range, transition, volatility shock).
- **H1:** directional bias and higher-timeframe structure.
- **M15:** entry setup, confirmation and stop/target research.

The machine-readable source of truth is `config/olympus_fx_research.json`. Changes to pairs, timeframes or risk limits require a reviewed configuration change and a regression test. Do not silently expand the universe.

## Recommendation: regime-adaptive, multi-strategy ensemble

Do not optimise for a headline win rate. Optimise for net expectancy after realistic costs, drawdown containment, and stability across unseen market regimes.

### Strategy sleeves

1. **Trend continuation (primary):** trade pullbacks or breakouts in the direction of a higher-timeframe trend. Use a slow trend filter, volatility-normalised momentum, and a volatility-aware stop. Avoid chasing extended candles.
2. **Range mean reversion (conditional):** only activate when the regime classifier identifies a stable range and volatility/liquidity filters pass. Use bounded entries near range extremes; disable during news shocks and volatility expansion.
3. **Breakout / volatility expansion (conditional):** trade confirmed compression-to-expansion moves, requiring a close or retest confirmation and a spread/slippage gate.
4. **No-trade regime:** when regime confidence is weak, spreads widen, data is stale, event risk is high, or strategies disagree materially, the correct action is no trade.

These are research sleeves, not a claim that any one is profitable. Research EURUSD and GBPUSD separately before portfolio combination; their USD exposure can make apparently separate positions correlated.

## Multi-agent responsibilities

- Market data: timestamp, bid/ask, spread, session and source-quality validation.
- Regime: H4 trend/range/transition/shock probabilities with calibrated confidence.
- Directional-bias specialist: H1 direction and market structure.
- Trend specialist: H1-aligned pullback quality and M15 trigger.
- Mean-reversion specialist: range boundaries and invalidation; disabled outside stable range regimes.
- Volatility specialist: ATR/realised volatility, stop distance and volatility shock detection.
- Event-risk specialist: scheduled macro-event blackout and spread/volatility anomaly flags.
- Execution-cost specialist: spread, commission, swap, slippage and broker constraints.
- Portfolio/risk governor: account-currency risk, correlated USD exposure, margin and daily/weekly circuit breakers.
- Executive coordinator: aggregates evidence; cannot override a risk veto.

Every specialist emits a structured record: signal, confidence, timestamp, inputs, rationale, invalidation and expiry. LLM agents may explain and challenge evidence; they must not invent prices, override deterministic risk checks, or directly call the broker.

## Initial risk policy for research

- **Maximum demo risk per trade: 0.25% of current equity.** This is a hard ceiling, not a required allocation.
- Aggregate open stop-risk: maximum 1% of equity across both pairs combined.
- Daily stop: 1.5% equity during demo; weekly stop: 4%; trigger a hard pause and operator review.
- Position sizing must use broker-calculated account-currency loss, include estimated transaction costs where possible, and round volume down. If minimum volume breaches the risk budget, skip the trade.
- No martingale, grid averaging, loss-recovery sizing, or unbounded pyramiding.
- Reject trading on stale prices, missing stops, uncertain fills, terminal disconnects, excessive spread, abnormal slippage, or unresolved order state.
- Correlated EURUSD/GBPUSD positions share one portfolio risk budget; do not treat them as independent risk.

The existing paper-ledger 3% daily ceiling and 2% gross open-risk cap are looser safety ceilings, not the recommended operating targets. They must not override this tighter research policy.

## Research protocol

1. Freeze a strategy specification and parameter ranges before each experiment.
2. Use chronological train/validation/test splits and rolling walk-forward evaluation. No random shuffling of time series.
3. Include spread, commissions, swaps, variable slippage, latency, rejected orders, partial fills and broker-specific symbol economics.
4. Evaluate expectancy, profit factor, max drawdown, time under water, tail loss, exposure, turnover and performance by pair/session/regime—not win rate alone.
5. Use bootstrap confidence intervals and parameter-stability tests. Reject strategies whose profitability depends on a narrow parameter peak.
6. Run unseen out-of-sample periods, then at least 8-12 weeks of demo forward testing with a meaningful trade sample before considering any live review.
7. Reconcile every MT5 request, response, position and deal against the durable journal. Uncertain order state means stop and reconcile, never blind retry.

## Deployment stages

- Stage 0: read-only Exness demo account connection and symbol/quote metadata.
- Stage 1: paper ledger fed by MT5 demo quotes; no broker orders.
- Stage 2: opt-in, tightly capped demo orders only after code review, tests and separate explicit operator approval.
- Stage 3: demo forward validation and independent risk review.
- Stage 4: live readiness review only. **Live execution remains disabled** and is not part of this implementation.

There is no perfect strategy. The engineering objective is a system that knows when it does not have an edge and safely does nothing.
