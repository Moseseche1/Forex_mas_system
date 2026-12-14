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
- Optional OANDA read-only quotes and completed candles. Configure `OANDA_API_KEY`, `OANDA_ACCOUNT_ID`, and optionally `OANDA_API_URL`. Practice API is the default. No order endpoints are implemented.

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
- `GET /paper/account`, `GET /paper/orders`, `POST /paper/orders`, `POST /paper/orders/{order_id}/close` — simulated paper ledger only
- `GET /market/status`, `/market/quote/{symbol}`, `/market/candles/{symbol}` — optional OANDA read-only data; returns 503 when unconfigured

## Multi-agent research
The initial ensemble is deterministic and explainable: market-intelligence (EMA trend), quantitative-research (RSI momentum), market-regime, volatility and risk specialists feed portfolio consensus; the executive role reports the result. The analysis runs only when requested. No continuous background agents, autonomous LLM loop or broker execution worker is active.

## Supervised orchestration (feature branch)
- `POST /agents/orchestrate` coordinates the existing deterministic ensemble and returns a trace ID, specialist analysis, independent risk/volatility gate results and an explicit research-only execution status.
- The endpoint requires a timezone-aware `data_as_of` timestamp and fails closed when market data is older than five minutes or materially future-dated.
- The coordinator enforces the configured maximum drawdown and the existing 1% per-trade risk ceiling. A risk veto, volatility veto, missing consensus, invalid analysis or stale timestamp results in `no_trade`.
- Every orchestration attempt is written to a SQLite audit store. By default the database is `data/olympus_audit.sqlite3`; set `OLYMPUS_AUDIT_DB` to a durable mounted path in deployed environments. Only a SHA-256 hash of the input prices is stored, not the raw price series.
- If audit persistence fails, the coordinator returns `no_trade`. The audit database must be backed up and monitored; a local ephemeral filesystem is not durable across replacement deployments.
- This is supervised request/response orchestration, not a continuously running worker. It does not connect to MT5, submit, queue or manage broker orders, and it does not make live trading available.

## Backtesting caveats
The backtester is a research baseline, not evidence of a profitable strategy. Supply broker-correct tick size/value, lot constraints, account-currency conversion, spread, commission and slippage. It does not yet model swaps, financing, partial fills, variable spreads, latency, margin liquidation, multi-currency conversion or portfolio-level correlated exposure. Results must be independently reconciled with broker data before use.

## Remaining production gates
1. Validate OANDA market-data freshness, rate limits and provider outages against live read-only practice credentials.
2. Add robust account-currency conversion and broker contract metadata for each symbol.
3. Add portfolio exposure/correlation controls and reconcile all paper fills against trusted broker market data.
4. Integrate trusted Exness broker-server time and continuous unrealized-equity marks before enabling the daily risk gate in a running paper environment.
5. Expand the on-demand specialist analysis into a supervised orchestration service with durable state, scheduling, audit events and failure recovery.
6. Run out-of-sample and walk-forward research with multiple market regimes.
7. Only after independent review, consider a separately isolated MT5 Windows worker. It must have its own hard risk gate, idempotency, reconciliation, kill switch and explicit operator enablement.

No return or accuracy is promised. Do not run live funds based on backtest output.


## Paper execution foundation (Phase 2)
- Paper orders are simulated at the caller-supplied reference entry price; this is not a live quote or broker fill.
- A SQLite ledger persists the paper account, open/closed positions, idempotency keys and contract economics. Set `OLYMPUS_PAPER_DB` to a durable mounted path in deployments.
- Each order is sized using the existing broker tick-economics risk calculator, with a maximum 1% equity risk per trade. Aggregate open stop-risk is capped at 3% of equity; the configured maximum drawdown blocks new entries at 3%; open positions are hard-capped at five.
- Duplicate idempotency keys with identical requests return the original order; reusing a key with different inputs is rejected.
- Closing a position realizes simulated P&L using the contract economics persisted at entry. Automatic stop/target triggering is added in the Phase 2 exit increment using completed OHLC candles and conservative stop-first assumptions. Variable spread, partial fills, swap, margin and continuous unrealized mark-to-market are not implemented yet.
- These endpoints never connect to MT5 or send broker orders. They are a foundation for testing, not evidence of profitability or live-trading readiness.

## Simulated candle exits and daily risk controls (Phase 2 increment)
- POST /paper/candles/{symbol}/process accepts a completed OHLC candle and processes matching open paper positions once per symbol/timeframe/candle timestamp. Stop-loss wins when stop and target are both touched in one candle. A stop gap fills at the worse candle open; a target gap receives no price improvement.
- POST /paper/risk/daily/mark records an equity mark using a timezone-aware broker-server timestamp. The date in that timestamp is the broker trading-day key; do not substitute the user's local date.
- GET /paper/risk/daily?broker_server_time=... reports the current broker-day status. The daily ledger persists starting equity, latest equity, loss fraction and a sticky halt flag across restarts.
- The approved default OLYMPUS_DAILY_LOSS_LIMIT is 0.02 (2%); lower positive values are allowed, and invalid values fail closed. Before each new entry, the API refreshes equity using bid/ask quotes for every currently open symbol. If any required quote is missing or invalid, the entry is rejected. The chosen value cannot change during a broker trading day.
- The API requires an offset-aware broker server timestamp on new paper orders and the daily ledger must be initialized with an equity mark before entries. A real Exness server-time adapter is not yet integrated; timestamps must come from a trusted broker clock before relying on this control.
- Risk-reducing closes remain allowed after a daily halt. The caller must supply fresh bid/ask quotes for all open-position symbols with each new entry and may use POST /paper/risk/daily/mark-to-market for interim marks. The paper system does not yet have a continuous Exness/MT5 quote feed, so it cannot guarantee immediate intraday halts without an external scheduler and trusted quote adapter.
- Historical replay uses core/backtest.py: a signal at candle close enters at the next candle open, and stop-first is assumed for intrabar conflicts. This remains OHLC approximation; it cannot know the true tick sequence inside a candle. Add realistic spread, slippage and commissions and test out-of-sample before drawing conclusions.


## Adaptive candle and intrabar trailing (paper-only)
- `POST /paper/trailing/{symbol}/quote` accepts each fresh bid/ask quote. Long positions are marked at bid and shorts at ask. It updates a favorable-price watermark and only tightens the protective stop after a 0.75R favorable excursion. The trailing distance is the greater of 1.5 ATR and 0.8R, and the stop is constrained to remain at least one tick behind the executable-side quote.
- The intrabar endpoint updates the stop on every fresh quote and closes the paper position immediately when the executable-side quote crosses the active stop or target. It does not connect to a broker or run a background quote subscriber; a supervised caller must feed the quote stream.
- `POST /paper/trailing/{symbol}/candle` accepts completed M1/M5/M15/M30/H1/H4/D1 candles. It maintains a 14-candle ATR estimate and extends the target by one current R only after a directional candle closes beyond the previous candle's extreme. Target extensions are capped at three per position.
- Process the completed candle through the existing `/paper/candles/{symbol}/process` exit endpoint before calling the trailing candle endpoint. Candle-close trailing changes then apply from the next quote/candle, avoiding same-candle look-ahead bias.
- The quote/candle endpoints require a caller-supplied timestamp with timezone offset and reject stale or duplicate observations. They are request-driven: no always-on MT5/Exness quote stream, tick worker, or live execution adapter is included.
- The trailing logic is a research policy, not a validated trading edge. Validate on historical tick data and paper forward tests, including spread, slippage, gaps, latency, and broker-specific stop-distance rules before considering any live system.
