# Olympus FX — Research and Paper-Trading Platform

## Safety status
This release is **research/paper-only**. It does not submit broker orders. Legacy MT5 execution modules are disabled compatibility shims. Do not add broker credentials to GitHub or the API container.

## Capabilities
- FastAPI health, status and dashboard endpoints.
- Seven role-labelled, deterministic research roles exposed on demand; there is no continuous agent worker or autonomous LLM loop.
- Deterministic EMA crossover and RSI calculations.
- Position sizing from broker tick economics, rounding volume down and rejecting a minimum lot that breaches the risk budget.
- OHLC backtesting with next-bar entries, spread, slippage, commission included in position sizing and conservative stop-first handling when both stop and target are touched.
- CSV historical-price ingestion with OHLC and strictly increasing ISO timestamp validation.
- Optional OANDA read-only quotes and completed candles. Configure `OANDA_API_KEY`, `OANDA_ACCOUNT_ID`, and optionally `OANDA_API_URL`. Practice API is the default. No OANDA order endpoints are implemented.
- Optional Exness MT5 Windows gateway: read-only account/symbol access for confirmed Exness DEMO accounts; demo order method is opt-in and defaults off. REAL accounts are rejected unconditionally.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload
```
Open `http://localhost:8000/dashboard` or `/docs`.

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
- `GET /health`, `GET /status`, `GET /agent/{id}`
- `POST /start`, `POST /stop`, `POST /kill` (kill requires `X-Admin-Token`)
- `POST /risk/position-size` — risk-limited lot sizing
- `POST /backtest` — deterministic OHLC simulation, no broker interaction
- `POST /signals/ema-crossover` — deterministic research signals
- `POST /agents/analyze` — explainable specialist-agent consensus and risk veto
- `POST /paper/orders` — create a risk-sized simulated position in the durable SQLite ledger (never contacts a broker)
- `GET /paper/positions` — list simulated positions; filter with `status=open|closed`
- `POST /paper/positions/{id}/close` — close a simulated position at a supplied paper fill price
- `POST /paper/marks` — record explicitly supplied mark prices for open paper positions (no market-data fetch)
- `GET /paper/risk?day_start_equity=1000` — realized + mark-to-market P&L, open risk, and daily loss-halt status
- `GET /paper/events` — append-only-style audit event history (paper actions and mark updates)
- `GET /market/status`, `/market/quote/{symbol}`, `/market/candles/{symbol}` — optional OANDA read-only data; returns 503 when unconfigured
- `GET /broker/exness/mt5/status`, `/broker/exness/mt5/symbol/{symbol}` — authenticated, read-only Exness MT5 demo account and contract metadata; requires Windows MT5 host and Exness DEMO credentials

## Multi-agent research
The initial ensemble is deterministic and explainable: market-intelligence (EMA trend), quantitative-research (RSI momentum), market-regime, volatility and risk specialists feed portfolio consensus; the executive role reports the result. The analysis runs only when requested. No continuous background agents, autonomous LLM loop or broker execution worker is active.

## Backtesting caveats
The backtester is a research baseline, not evidence of a profitable strategy. Supply broker-correct tick size/value, lot constraints, account-currency conversion, spread, commission and slippage. It does not yet model swaps, financing, partial fills, variable spreads, latency, margin liquidation, multi-currency conversion or portfolio-level correlated exposure. Results must be independently reconciled with broker data before use.

## Paper ledger access and risk boundaries
Paper ledger routes require the configured KILL_SWITCH_TOKEN in the X-Admin-Token header. The first operator-declared day-start equity supplied for each UTC date is persisted and cannot be increased by later requests; it is not broker-verified. Open positions require marks no older than 60 seconds for risk checks; missing or stale marks block new paper positions. Daily loss checks include realized plus mark-to-market P&L. Aggregate open stop-risk plus the proposed position is capped at 2% of current equity. The per-trade risk ceiling remains 1%, and the daily loss halt is hard-capped at 3%. Mark prices are supplied explicitly; this endpoint does not fetch or verify market prices.

## Exness MT5 gateway
The optional `services/mt5_exness.py` gateway is designed to run on the Windows machine with the official Exness MT5 terminal. Install `requirements-mt5.txt` on that Windows host only. Copy `.env.mt5.example` to a private environment file and supply demo credentials outside source control. The gateway verifies the connected account server and MT5 account trade mode; it refuses REAL accounts. Read-only connection is separate from demo order submission. Demo orders remain disabled unless `MT5_ENABLE_DEMO_ORDERS=true` is explicitly configured. Each demo request requires a unique client order ID and is journaled before submission to reduce duplicate-order risk. This is an initial gateway implementation and has not yet been validated against a real Exness terminal; use a demo account only.

There is intentionally no live-execution environment switch. `submit_live_order` always raises a hard-block exception. Do not add live credentials or enable live trading in this branch.

## Strategy recommendation
See [docs/STRATEGY_RESEARCH_POLICY.md](docs/STRATEGY_RESEARCH_POLICY.md) for the regime-adaptive ensemble, specialist roles, conservative risk policy and walk-forward validation protocol.

## Remaining production gates
1. Validate OANDA market-data freshness, rate limits and provider outages against live read-only practice credentials.
2. Add robust account-currency conversion and broker contract metadata for each symbol.
3. Add broker-verified account-equity baselines, broker-specific fill modelling, and mark-price provenance checks.
4. Add currency-level exposure/correlation controls; the current 2% gross open-risk cap is not a correlation model.
5. Expand the on-demand specialist analysis into a supervised orchestration service with durable state, scheduling, audit events and failure recovery.
6. Run out-of-sample and walk-forward research with multiple market regimes.
7. Only after independent review, consider a separately isolated MT5 Windows worker. It must have its own hard risk gate, idempotency, reconciliation, kill switch and explicit operator enablement.

No return or accuracy is promised. Do not run live funds based on backtest output.
