# Olympus FX — Polymorphic Adaptive Intelligence

## Purpose

This layer adds regime-selected specialist agents, a supervisory coordinator,
deterministic risk vetoes, an experiment journal, and evidence gates for strategy
candidates. It is research infrastructure, not a claim of sentience.

## Runtime behavior

- Trend continuation is eligible only when H1 and H4 directional bias agree in a trend regime.
- Mean reversion is eligible only in a range regime and at RSI extremes (<=30 or >=70).
- Breakout research is eligible only in a volatility-expansion regime with an explicit confirmed direction.
- Conflicting specialists, insufficient consensus, missing safety context, or any risk veto produce no-trade.
- Risk defaults match the frozen Olympus policy: 0.25% per trade, 1% aggregate open stop-risk,
  1.5% daily loss halt, and 4% weekly loss halt. Spread limit is a configurable research guard
  and must be calibrated per instrument/session before use.

## Learning and self-improvement

The SQLite LearningJournal stores experiment scorecards. Candidate evaluation requires:
- at least 200 total observations and 100 out-of-sample trades;
- positive expectancy and bootstrap lower confidence bound;
- profit factor >= 1.2;
- maximum drawdown <= 8%;
- a passing walk-forward stability check.

Passing means eligible for human review only. It does not authorize promotion, mutate
production code, alter risk limits, or enable broker execution. Model-generated code,
if introduced later, must be sandboxed, versioned, reviewed, and tested before any release.

## Security and execution boundary

- No broker connector is called by this module.
- No order submission API is exposed.
- Every coordinator response explicitly reports execution unauthorized.
- Live execution remains disabled; demo order submission remains disabled.
- Do not treat confidence scores as calibrated probabilities until calibration is measured.

## Known limitations / next integrations

The first implementation uses transparent deterministic specialist rules. It does not yet
train online models, use an LLM, retrieve economic-calendar data, or consume Exness candles.
Next work should connect the read-only MT5 market-data adapter, add provenance and freshness
metadata, then evaluate agents against synchronized historical data with realistic costs.
