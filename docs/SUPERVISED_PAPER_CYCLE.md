# Supervised paper cycle

`POST /paper/cycles/run` joins the local read-only Exness MT5 adapters, the
configured H4/H1/M15/M5 research timeframes, the specialist/model supervisor,
portfolio market-risk diagnostics, and the durable SQLite paper ledger. It
requires an authenticated operator request and an explicit `cycle_key` for
idempotency. `GET /paper/cycles/metrics` reports cycle volume, accepted and
blocked proposals, block reasons, latency, ledger consistency checks, and
realized paper outcomes only after explicit paper closes.

## Preconditions

- `MT5_READ_ONLY_ENABLED=true` is set only on the Windows workstation with the
  intended MT5 terminal already available. The integration calls read-only
  `initialize`, quote, candle, instrument, and account snapshot methods; it does
  not invoke account login or any order, position mutation, close, or delete API.
- `config/olympus_fx_operating_profile.json` contains an operator-verified exact
  mapping for the requested canonical symbol. The integration does not infer
  broker suffixes.
- The quote and each completed candle capture must pass provider, identity,
  freshness, completeness, reliability, and safety-flag checks.
- All four required timeframe analyses must agree directionally. The supervisor
  independently checks data freshness, portfolio provenance, drawdown, open
  risk, spread, kill switch, and complete market-risk diagnostics.
- Portfolio risk inputs must be verified. The current local MT5 portfolio
  adapter deliberately reports `portfolio_evidence_verified=false`, so its
  evidence blocks paper proposals until the verification gap is addressed.
- A directional research decision alone does not create a paper position. The
  operator must supply a valid stop and explicit cost assumptions. Broker tick
  economics and the 1% per-trade cap are then checked again before the ledger
  commit; the ledger also retains its 2% aggregate open-risk and 3% daily-loss
  guards.

## Recovery and evidence

The journal uses unique cycle keys and request fingerprints. Replays with the
same request return the recorded result; reuse with changed inputs is rejected.
A prepared journal entry can resume its ledger commit after interruption, and
the paper-position table has a unique cycle key so a repeated commit cannot
duplicate a position. Transient read errors are retryable. Stale or incomplete
evidence is recorded as a blocked cycle and requires a new cycle key after the
source data changes.

Latency and cycle counts describe software behavior, not strategy performance.
Realized P&L appears only for positions explicitly closed in the paper ledger;
open-position performance is not estimated in the report. Every cycle response
retains `live_execution_enabled=false` and `orders_submitted=0`.

Automated validation uses deterministic fake MT5, portfolio, and model
providers. It cannot validate the local Exness terminal, broker sessions, or
real quote availability. A local terminal check remains separate and read-only.


## Continuous portfolio observation phase

The read-only portfolio adapter now reports separate UTC daily and weekly
observation-coverage diagnostics. Coverage is marked complete only when the
first sample is within 90 seconds of the period boundary, the latest sample is
within 90 seconds of the current observation time, and no adjacent samples are
more than 90 seconds apart. A coverage result describes Olympus-collected
samples only; it is not broker-side historical equity and does not, by itself,
verify portfolio provenance.

On the Windows workstation, with the intended MT5 terminal already connected,
start the observer:

```powershell
python -m scripts.monitor_portfolio_evidence --interval-seconds 60
```

Use Ctrl+C to stop it. Each snapshot is persisted to the existing local
`data/portfolio.sqlite3` database. The observer prints timestamps, coverage,
position-risk completeness, and safety flags; it does not print account login,
balance, or equity values. It does not submit or modify broker orders.

For a one-sample connectivity check:

```powershell
python -m scripts.monitor_portfolio_evidence --once
```

For a bounded test run:

```powershell
python -m scripts.monitor_portfolio_evidence --interval-seconds 60 --max-samples 10
```

The portfolio remains unverified until the independent broker identity,
position-risk, period-coverage, and reconciliation requirements are satisfied.
The implementation deliberately keeps `portfolio_evidence_verified=false`,
`live_execution_enabled=false`, and `orders_submitted=0`.
