# Olympus FX — Sprint 1 Backlog

## Goal
Lock the hybrid / major-pairs profile and prove the research pipeline cannot cross the broker-execution boundary.

## Selected operating profile
- Style: hybrid regime-aware routing.
- Universe: EURUSD, GBPUSD, USDJPY, USDCHF, USDCAD, AUDUSD, NZDUSD.
- Timeframes: H4 regime, H1 bias, M15 setup, M5 confirmation.
- Broker target: Exness MT5; exact symbol map is operator-supplied and verified locally.
- Current mode: read-only market data plus paper ledger.
- Future choice: live later, subject to a separate authorization and review.
- Per-trade risk ceiling: 1% of verified equity; stricter existing controls always prevail.

## Work items
- [x] Record user-selected operating profile.
- [x] Add machine-readable configuration.
- [x] Document architecture and service boundaries.
- [ ] Add strict profile loader and schema validation.
- [ ] Add allowlist tests for the seven major pairs and reject crosses/exotics/unknown symbols.
- [ ] Wire profile into research supervisor without relaxing current risk controls.
- [ ] Verify data validation for each exact Exness symbol mapping on the local Windows terminal.
- [ ] Run full CI after integration and inspect all failures.
- [ ] Review the combined PR stack before any merge.

## Non-goals
- No demo order placement.
- No live order placement.
- No auto-promotion of strategies.
- No risk-policy changes by agents or language models.
- No credentials committed to the repository.
- No unattended production scheduler.

## Exit criteria
All profile and allowlist tests pass; the research supervisor remains fail-closed; all execution flags are false; CI passes; and the operator can reproduce a data-quality report from the local Exness MT5 terminal.
