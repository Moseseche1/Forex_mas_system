# Supervised Olympus FX research orchestration

## Purpose

This phase adds a request-driven coordinator around the existing deterministic specialist-agent ensemble. Each cycle records the symbol, timeframe, recommendation, confidence, specialist outputs, and an explicit research-only execution boundary.

## Current scope

- Coordinates the existing market-intelligence, quantitative-research, market-regime, volatility, risk, portfolio-consensus, and executive analysis already implemented in `agents/engine.py`.
- Persists each completed research cycle to a separate SQLite audit journal.
- Reopens and queries cycle history after process restarts.
- Keeps broker execution impossible from this module: no broker SDK, credentials, order adapter, scheduler, or execution-authorisation path is imported or exposed.
- Keeps the existing 1% per-trade risk ceiling and specialist risk veto.

## Explicit non-goals

This is not yet a continuously running autonomous agent swarm. It does not fetch prices itself, schedule cycles, call an LLM, learn from outcomes, or place paper/live/demo orders. It is a supervised orchestration foundation that accepts supplied historical/market observations and stores an auditable analysis result.

## Next gates

1. Validate this module and the paper-ledger PR independently in CI.
2. Add provider-read-only market-data ingestion with freshness and outage checks.
3. Add durable event/audit records that join research cycles to paper fills.
4. Add portfolio-level open-risk and correlation controls before any paper execution automation.
5. Add a supervised scheduler with pause/resume, bounded retries, stale-data vetoes, and operator-visible health.
6. Conduct out-of-sample and walk-forward evaluation across multiple market regimes.

## Safety invariant

Every cycle must report `execution_authorized=false` and `broker_order_sent=false`. This branch does not enable or implement broker execution.
