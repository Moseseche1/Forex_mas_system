# Olympus FX — Research and Paper-Trading Platform

## Safety status
This release is **research/paper-only**. It does not submit broker orders. Legacy MT5 execution modules are disabled compatibility shims. Do not add broker credentials to GitHub or the API container.

## Capabilities
- FastAPI health, status, Command Centre and Jarvis-style voice/text operator console endpoints.
- Seven role-labelled, deterministic research roles exposed on demand; there is no continuous agent worker or autonomous LLM loop.
- Deterministic EMA crossover and RSI calculations.
- Timestamp-ordered historical replay with dataset fingerprinting and explicit next-bar simulation assumptions.
- Independent fail-closed risk checks for trade risk, daily/weekly drawdown, open portfolio risk, spread and feed freshness.
- Agent capability registry that separates active evidence-backed specialists from future evidence-dependent roles.
- Position sizing from broker tick economics, rounding volume down and rejecting a minimum lot that breaches the risk budget.
- OHLC backtesting with next-bar entries, spread, slippage, commission included in position sizing and conservative stop-first handling when both stop and target are touched.
- CSV historical-price ingestion with OHLC and strictly increasing ISO timestamp validation.
- Optional OANDA read-only quotes and completed candles. Configure `OANDA_API_KEY`, `OANDA_ACCOUNT_ID`, and optionally `OANDA_API_URL`. Practice API is the default. No order endpoints are implemented.
- Optional multi-provider advisory routing across xAI/Grok, OpenAI and Anthropic.
- SQLite-backed durable research memory and append-only hash-chained audit events (/audit/*).
- Read-only MCP server (python mcp_server.py) exposing market data, research memory and audit verification; no order or execution tools.
- Supervised event-driven research orchestration (/orchestration/cycle) with specialist/model agreement, pause/resume controls and durable audit events; it cannot execute orders. Configure at least two provider API keys to enable model consensus. Provider outputs are research-only and cannot submit orders.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload
```
Open `http://localhost:8000/dashboard`, `/operator` for the voice/text console, or `/docs`.

## Docker
```bash
cp .env.example .env
docker compose up --build
```

## Tests
```bash
pytest -q
```

## API
- `GET /health`, `GET /status`, `GET /agent/{id}`, `GET /operator`, `GET /command-center`, `GET /agents/registry`
- `POST /start`, `POST /stop`, `POST /kill` (kill requires `X-Admin-Token`)
- `POST /risk/position-size` — risk-limited lot sizing
- `POST /risk/evaluate` — independent fail-closed research risk gate
- `POST /replay` — timestamp-ordered EMA research replay with dataset fingerprint
- `POST /backtest` — deterministic OHLC simulation, no broker interaction
- `POST /signals/ema-crossover` — deterministic research signals
- `POST /agents/analyze` — explainable specialist-agent consensus and risk veto
- `POST /intelligence/route` — multi-provider structured advisory consensus (requires at least two configured providers)
- `POST /safety/release-evaluation` — fail-closed evaluation of future autonomous-release evidence; never enables live execution
- `POST /operator/analyze` — read-only OANDA candle analysis with deterministic specialists and optional model consensus

- `POST /paper/orders` — create a risk-sized simulated position in the durable SQLite ledger (never contacts a broker)
- `GET /paper/positions` — list simulated positions; filter with `status=open|closed`
- `POST /paper/positions/{id}/close` — close a simulated position at a supplied paper fill price
- `POST /paper/marks` — record explicitly supplied mark prices for open paper positions (no market-data fetch)
- `GET /paper/risk?day_start_equity=1000` — realized + mark-to-market P&L, open risk, and daily loss-halt status
- `GET /paper/events` — append-only-style audit event history (paper actions and mark updates)
- `POST /paper/cycles/run` — run one exact-symbol, multi-timeframe, supervisor-gated paper research cycle (admin token required)
- `GET /paper/cycles/metrics` — cycle counts, proposal blocks, latency, ledger integrity, and evidenced paper outcomes (admin token required)

See [the supervised paper-cycle runbook](docs/SUPERVISED_PAPER_CYCLE.md) for strict prerequisites and the current portfolio-provenance block.
- `GET /market/status`, `/market/quote/{symbol}`, `/market/candles/{symbol}` — optional OANDA read-only data; returns 503 when unconfigured
- `GET /portfolio/status`, `GET /portfolio/snapshot` — authenticated local MT5 read-only account intelligence; disabled by default
- `POST /orchestration/cycle` — one supervised, read-only research cycle; no order execution
- `POST /orchestration/pause`, `/orchestration/resume` — authenticated supervisor controls (`X-Admin-Token`)
- `GET /audit/events`, `/audit/memory`, `/audit/verify` — durable audit and research memory; all require `X-Admin-Token`

## Exness MT5 read-only portfolio intelligence

The optional adapter runs on the Windows workstation beside the official MT5 desktop terminal. It attaches to the terminal's existing logged-in session and reads account summary, open positions and stop-loss-based position risk. It does not store broker passwords, log in to accounts, or expose order placement, modification, closure or deletion methods.

Set `MT5_READ_ONLY_ENABLED=true` only on the local Windows workstation after installing the official MetaTrader5 Python package and signing in to the intended Exness demo account in MT5. Keep the API bound to localhost. `GET /portfolio/status` and `GET /portfolio/snapshot` require `X-Admin-Token`. Docker/Linux deployments do not provide the desktop terminal bridge.

Equity observations are stored locally in `OLYMPUS_PORTFOLIO_DB`. The adapter reports drawdown only against Olympus-observed samples; it explicitly does not claim complete broker-side daily/weekly history. Positions without a valid protective stop, or whose stop risk cannot be calculated in account currency, make open-risk evidence incomplete. Portfolio evidence remains unverified and the supervisor risk gate stays blocked until continuous drawdown accounting, broker reconciliation and local terminal validation are completed. This is account intelligence only, not permission to trade.

## Optional AI providers

Set `XAI_API_KEY`, `OPENAI_API_KEY`, and/or `ANTHROPIC_API_KEY` in the local `.env` file. Configure the model names with `XAI_MODEL`, `OPENAI_MODEL`, and `ANTHROPIC_MODEL`. At least two providers must return valid, aligned, adequate-quality opinions before a directional research consensus is reported. Missing providers, disagreement, low-quality data, provider errors, or a provider `no_trade` veto result in no trade. Never commit `.env` or API keys.

The `/operator` page provides browser-based speech-to-text where supported and text entry, plus spoken summaries where browser speech synthesis is available. Voice recognition support varies by browser. It is a command interface for market analysis, not an unrestricted desktop agent.

## Multi-agent research
The initial ensemble is deterministic and explainable: market-intelligence (EMA trend), quantitative-research (RSI momentum), market-regime, volatility and risk specialists feed portfolio consensus; the executive role reports the result. The analysis runs only when requested. No continuous background agents, autonomous LLM loop or broker execution worker is active.

## Autonomous release gates

The safety-gate evaluator is intentionally stricter than a backtest pass. Its proposed evidence thresholds include at least 90 forward-test days and 300 trades, positive net expectancy of at least 0.10R, profit factor of at least 1.20, forward maximum drawdown no greater than 3%, broker reconciliation of at least 99.9%, passing stress tests, independent review and one-time operator release approval. These are engineering acceptance thresholds, not a guarantee of future returns. A passing evaluation only qualifies the system for a separate release review; live execution remains disabled and no broker order endpoint exists.

## Backtesting caveats
The backtester is a research baseline, not evidence of a profitable strategy. Supply broker-correct tick size/value, lot constraints, account-currency conversion, spread, commission and slippage. It does not yet model swaps, financing, partial fills, variable spreads, latency, margin liquidation, multi-currency conversion or portfolio-level correlated exposure. Results must be independently reconciled with broker data before use.

## Persistent memory, audit and MCP

The SQLite store records timestamped research-cycle events and research memory. Audit events are hash-chained and /audit/verify checks the chain for accidental or unauthorized modification; this is tamper-evident, not cryptographic proof against a privileged host administrator. Back up the database and restrict filesystem permissions. Do not store API keys, passwords, account numbers or other secrets in memory payloads. The MCP server is started separately with python mcp_server.py and communicates over stdio. Its tools are read-only: quotes, candles, recent events, stored research memory, audit integrity and supervisor status. It has no broker order tool.

The supervisor runs a cycle only when requested. It records specialist outputs, calls the configured multi-model router, and returns no_trade if deterministic research and model consensus disagree or if either side vetoes. Pause/resume require the API admin token. This is supervised orchestration, not unattended 24/7 operation; there is no scheduler or live execution worker.

## Security hardening

The API validates safety-critical configuration at startup and refuses to start if live mode is enabled, the per-trade risk cap exceeds 1%, the drawdown cap exceeds 3%, or production admin authentication is weak. Audit and memory endpoints require the admin token. Docker publishes the API on localhost only by default; do not expose it publicly without TLS, an authenticated reverse proxy, rate limits and network controls. The MCP server is a separate stdio process and should only be connected to trusted local clients.

## Paper ledger access and risk boundaries
Paper ledger routes require the configured KILL_SWITCH_TOKEN in the X-Admin-Token header. The first operator-declared day-start equity supplied for each UTC date is persisted and cannot be increased by later requests; it is not broker-verified. Open positions require marks no older than 60 seconds for risk checks; missing or stale marks block new paper positions. Daily loss checks include realized plus mark-to-market P&L. Aggregate open stop-risk plus the proposed position is capped at 2% of current equity. The per-trade risk ceiling remains 1%, and the daily loss halt is hard-capped at 3%. Mark prices are supplied explicitly; this endpoint does not fetch or verify market prices.

## Remaining production gates
1. Validate OANDA market-data freshness, rate limits and provider outages against live read-only practice credentials.
2. Add robust account-currency conversion and broker contract metadata for each symbol.
3. Add broker-verified account-equity baselines, broker-specific fill modelling, and mark-price provenance checks.
4. Add currency-level exposure/correlation controls; the current 2% gross open-risk cap is not a correlation model.
5. Expand the on-demand specialist analysis into a supervised orchestration service with durable state, scheduling, audit events and failure recovery.
6. Run out-of-sample and walk-forward research with multiple market regimes.
7. Only after independent review, consider a separately isolated MT5 Windows worker. It must have its own hard risk gate, idempotency, reconciliation, kill switch and explicit operator enablement.

No return or accuracy is promised. Do not run live funds based on backtest output.


## Supervised risk and research diagnostics

Every supervised orchestration cycle now requires complete risk evidence before any model provider is called. Required operator-supplied portfolio evidence includes daily drawdown, weekly drawdown and aggregate open risk. The cycle independently measures current quote spread from the read-only OANDA pricing endpoint, checks both quote and completed-candle freshness, and reads the internal emergency kill-switch state. Missing or breached evidence blocks the cycle and is written to the audit ledger. The emergency stop is latched; an authenticated POST /kill/reset is required before research runtime can be started again. Resetting this latch does not enable broker execution.

The deterministic ensemble now includes:
- Trend persistence using a 20-bar efficiency ratio.
- Market structure using a 20-bar closing-price breakout check; contradictory breakouts veto a directional conclusion.
- Realized volatility using the latest 20 returns.
- Three-way directional voting across EMA trend, RSI momentum and trend persistence. Volatility, risk or contradictory structure can veto.

Historical simulation now reports per-trade risk amount, R-multiple, expectancy in R, average win/loss, maximum consecutive losses and total commission. It validates finite numeric inputs and records both a dataset fingerprint and a separate simulation fingerprint that includes the full backtest configuration. These remain modelled OHLC assumptions, not broker fills or a guarantee of real execution costs.

The supervised cycle request now requires daily_drawdown, weekly_drawdown and open_risk_fraction. These values must come from a trusted portfolio/accounting source before a real connected workflow is considered. Do not manually guess them. No broker execution interface is present.
