# Connecting Olympus FX to Exness MT5 (read-only)

## Architecture

The Exness MT5 terminal runs on the user's Windows host. The Python MetaTrader5
package connects to that locally installed terminal. Olympus reads completed
EURUSD/GBPUSD M15, H1 and H4 candles, normalizes timestamps to UTC, and sends
features to the existing multi-timeframe intelligence layer.

The API container or Linux deployment cannot directly host the official Windows
MetaTrader5 Python integration. Keep the broker gateway on the Windows machine.
Do not expose the MT5 terminal or its credentials to the public internet.

## One-time Windows setup

1. Install the official Exness MetaTrader 5 terminal from Exness.
2. Open MT5 and sign in to an Exness DEMO account. Confirm the server name is an
   Exness demo/trial server, not a REAL account.
3. In Market Watch, locate EURUSD and GBPUSD. Record their exact symbol names,
   including any broker suffix such as `EURUSDm`.
4. Install a supported 64-bit Python version on the same Windows machine.
5. Clone the Olympus repository and create a virtual environment:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pip install -r requirements-mt5.txt
   ```
6. Copy `.env.mt5.example` to a private `.env` file. Set:
   - `MT5_ACCOUNT_LOGIN`: demo account login number
   - `MT5_ACCOUNT_PASSWORD`: demo account password
   - `MT5_ACCOUNT_SERVER`: exact server name shown by MT5
   - `MT5_TERMINAL_PATH`: optional full path to terminal64.exe
   - `MT5_SYMBOL_EURUSD` and `MT5_SYMBOL_GBPUSD`: exact Market Watch symbols
7. Keep `MT5_ENABLE_DEMO_ORDERS=false`. Never commit `.env` or send credentials
   in chat, screenshots, GitHub issues, or pull requests.

## Start and verify

Start the API locally on the Windows host:

```powershell
uvicorn main:app --host 127.0.0.1 --port 8000
```

The API is bound to localhost in this example. Configure `KILL_SWITCH_TOKEN`
in the private environment and provide it as `X-Admin-Token` for protected routes.

Check demo connection status:
```powershell
curl http://127.0.0.1:8000/broker/exness/mt5/status -H "X-Admin-Token: YOUR_LOCAL_ADMIN_TOKEN"
```

Read 500 completed M15 candles:
```powershell
curl http://127.0.0.1:8000/broker/exness/mt5/candles/EURUSD/M15?count=500 -H "X-Admin-Token: YOUR_LOCAL_ADMIN_TOKEN"
```

Build the H4/H1/M15 research snapshot:
```powershell
curl http://127.0.0.1:8000/broker/exness/mt5/research/EURUSD?count=500 -H "X-Admin-Token: YOUR_LOCAL_ADMIN_TOKEN"
```

Repeat for GBPUSD. The research route returns the latest 100 snapshots.

## Data contract and safety

- Only exact configured EURUSD/GBPUSD broker symbols are accepted; suffix guessing is disabled.
- Only M15, H1 and H4 are accepted.
- MT5 position 0 (the forming candle) is excluded by requesting from position 1.
- A second timestamp check rejects bars that have not fully elapsed.
- Candle timestamps are UTC-aware; OHLC geometry and chronological order are validated.
- Response includes last-bar age, stale-data flag, quote age and spread where a valid quote exists.
- Missing or stale quote data must veto any future trade proposal.
- API routes require the admin token and always shut down the MT5 terminal connection after the request.
- This adapter has no order submission method. Demo order submission remains disabled and live execution remains disabled.

## Before using the feed for strategy evaluation

1. Confirm the broker's exact symbol names and contract metadata.
2. Compare sampled MT5 candles against the MT5 terminal chart for each timeframe.
3. Test candle boundary alignment, missing bars, weekend gaps, daylight-saving transitions,
   quote staleness, spread spikes and terminal disconnections.
4. Persist immutable raw snapshots with retrieval time and provider provenance.
5. Add economic-calendar event windows and transaction-cost-aware backtesting.
6. Do not treat a successful API response as evidence of strategy profitability.
