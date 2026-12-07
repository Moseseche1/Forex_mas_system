# Olympus FX — Hybrid Major-Pairs Architecture

## 1. Operating decision

This profile configures Olympus FX for a hybrid, regime-aware research system covering the seven conventional major USD currency pairs: EURUSD, GBPUSD, USDJPY, USDCHF, USDCAD, AUDUSD and NZDUSD.

These are canonical market identifiers, not assumed Exness terminal symbols. The broker adapter must use an explicit, operator-verified mapping for the exact symbol names shown in the user's Exness MT5 Market Watch. Suffix guessing is prohibited.

Execution choice is **live later**. The current implementation remains research and paper only: read-only market data, simulated paper ledger, no demo orders and no live orders. The future live path is not implemented or enabled by this profile.

## 2. System boundaries

1. **Market-data adapters** — read-only MT5/Exness instrument metadata, quotes and completed candles. Validate source, timestamps, spread, tick economics, candle integrity and symbol mapping before data enters research.
2. **Market intelligence** — leakage-safe H4 regime classification and H1 directional context; M15 setup and M5 entry-confirmation data are derived only from completed candles.
3. **Specialist strategy agents** — independent, explainable research proposals for trend continuation, range mean reversion and confirmed volatility breakout. Each returns a structured proposal, evidence, invalidation level and expiry; agents cannot place orders.
4. **Regime router / coordinator** — routes to the appropriate specialist only when the regime and evidence qualify. Conflicting, incomplete or low-quality evidence resolves to no-trade.
5. **Independent risk governor** — deterministic and separate from model/agent outputs. Recomputes stop-based risk using verified broker tick economics, account currency, volume step and minimum lot; applies existing portfolio, correlation, daily-loss, drawdown and kill-switch controls. It can veto every proposal.
6. **Paper execution and ledger** — records simulated entries, exits, fees, spread, slippage, stop/target outcomes and immutable audit events. No broker order endpoint is called.
7. **Supervisor / API / reporting** — starts a research cycle on demand, records state and provides health, diagnostics and operator reports. Any future scheduler remains disabled until reliability gates pass.
8. **ATLAS / Dots / Codex support layer** — may review research, explain decisions, inspect tests, prepare code changes and report system health. It is not a trading runtime and has no authority to change risk limits or bypass the risk governor.

## 3. Hybrid strategy routing

| Market regime | Candidate research specialist | Required behavior |
|---|---|---|
| Directional / trending | Trend continuation | Require H4 trend regime and H1 directional alignment |
| Balanced / ranging | Range mean reversion | Require a validated range and avoid entries during regime transition |
| Volatility expansion / breakout | Confirmed volatility breakout | Require a completed-candle breakout and confirmation; reject late/chased entries |
| Unclear, conflicting or transition | No-trade | Abstain and log the reason |

The router is deterministic in the first implementation. LLMs may summarize evidence or challenge assumptions, but their output is advisory and cannot create an order, change a stop, change risk, or override a veto. No strategy is considered profitable because it has a plausible narrative or a strong in-sample result.

## 4. Risk and execution policy

- Reference research equity: USD 100.
- Per-trade risk ceiling: 1% of current verified equity. This is a ceiling, not a target. Any stricter existing control remains in force.
- Size positions from stop distance and broker-native tick value/size, including account-currency conversion. Round volume down.
- Reject a trade if the broker minimum volume would exceed the risk budget or if any required economic field is missing.
- Require portfolio exposure, correlation/stress, daily-loss, drawdown, spread, quote-freshness and kill-switch checks.
- No stop-loss means no eligible proposal.
- Missing, stale, future-dated or inconsistent data means no trade.
- The risk governor is not an AI agent and its policy cannot be mutated by agents.
- Paper simulation must include realistic spread, commission and slippage assumptions and record their provenance.
- No broker execution code is to be enabled in this sprint. Future execution requires a separately reviewed adapter, idempotency, pre-trade checks, post-trade reconciliation, emergency stop and explicit operator authorization.

## 5. Data and state flow

MT5 read-only adapter → validated market snapshot → H4/H1 intelligence → M15/M5 specialist proposals → regime router → deterministic risk governor → paper ledger → audit/report

Each research cycle should persist cycle ID and UTC timestamps; exact broker and canonical symbols; data source and freshness/integrity results; strategy version and configuration hash; regime classification and specialist evidence; proposal, invalidation, stop and target assumptions; risk calculation inputs and veto/pass reasons; paper fill assumptions and realized simulated result.

Never persist passwords, investor passwords, API keys or terminal secrets in GitHub, logs or model prompts. Credentials stay in local secure environment configuration.

## 6. Acceptance gates

### Gate A — profile and data integrity
- Profile schema validates and only the seven major pairs are allowed.
- All seven pairs require explicit exact Exness symbol mappings before local data validation.
- Quote freshness, spread, broker contract economics and completed candle checks pass.
- No symbol suffix is inferred.

### Gate B — hybrid research
- Regime routing is deterministic and reproducible.
- Closed-candle-only behavior is tested for look-ahead leakage.
- Disagreement, regime transition and missing evidence produce no-trade.
- Specialist agents cannot call broker execution methods.

### Gate C — paper evidence
- Paper ledger reconciles every simulated position and audit event.
- Backtests use realistic costs and out-of-sample / walk-forward partitions.
- Results are evaluated across multiple market regimes and compared with simple baselines.
- No performance claim is made from a single backtest or short sample.

### Gate D — future demo/live review
- Demo order execution is a separate future phase and is not enabled now.
- Live execution is not implemented. It requires a new explicit decision after independent code, risk, security and operational review.
- A successful CI run or paper result alone is never authorization for live funds.

## 7. First development sprint

**Sprint objective:** make the selected operating profile explicit and establish the controlled path from existing read-only Exness data to reproducible hybrid research.

1. Add the machine-readable hybrid / major-pairs operating profile.
2. Document service boundaries, strategy routing, data flow and execution safety.
3. Validate exact Exness symbol mappings on the local Windows MT5 terminal; do not infer suffixes.
4. Add profile-schema and allowed-symbol tests.
5. Wire the validated profile into the existing supervisor without changing any existing risk limits.
6. Run the full CI suite and report the result; keep all PRs draft until the combined integration is reviewed.

**Definition of done:** profile loads and validates; only major pairs are accepted; unknown mappings fail closed; all existing tests pass; no broker order submission method is reachable from the research cycle; execution flags remain false.
