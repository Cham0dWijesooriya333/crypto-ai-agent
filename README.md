# Prime Edge Crypto

A local, research-only crypto market analysis application. Enter one Binance USD-M symbol (such as `BTC`, `ETH`, or `SOL`) to see the market overview, news research, machine-learning context, and final AI assessment. It combines:

- **Binance USD-M Futures public market data** via CCXT (no Binance API key and no trade permissions).
- **Technical analysis**: RSI, MACD, EMA 9/20/21/50/200, SMA, ATR, Bollinger Bands, ADX, volume, momentum, volatility, and recent support/resistance.
- **ML analysis**: logistic-regression direction classifier calibrated on a chronological calibration window and evaluated on a later holdout. The directional probability is not the probability of a profitable trade.
- **Grok live research**: xAI Responses API with web search (and optional public X search) to summarize recent crypto news/discussion with sources.
- **OpenAI final assessment**: Responses API structured output to return LONG / SHORT / WAIT, entry zone, stop, take profits, confidence, factors, invalidation and time horizon.
- **React interface**: one-symbol analysis, a Binance price refreshed every five seconds, and an optional margin/leverage calculator showing notional, estimated quantity, and estimated taker fees. The calculator does not place orders.

**Safety boundary:** This project does not place orders, manage positions, connect to authenticated Binance endpoints, or hold exchange trading credentials. The calculator uses an editable standard taker-fee estimate, not the user's account-specific commission; funding, slippage, and price movement are excluded. A LONG/SHORT label is a research scenario only, not a command to trade. Statistical profitable-trade probability is reported as unavailable until a strategy is backtested; AI confidence and ML direction probability are not win probabilities. WAIT is the default when providers are not configured or a setup fails risk validation.

## Project structure

```text
crypto-ai-agent/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   └── services/
│       ├── binance_service.py
│       ├── market_data_service.py
│       ├── indicators.py
│       ├── ml_service.py
│       ├── sentiment_service.py
│       ├── ai_decision_service.py
│       ├── risk_service.py
│       ├── llm_client.py
│       └── history_service.py
├── frontend/
│   ├── src/App.jsx
│   ├── src/styles.css
│   ├── package.json
│   └── vite.config.js
├── data/                         # SQLite history is created here
├── tests/
├── .env.example
├── setup_windows.bat
├── run_windows.bat
├── run_frontend_windows.bat
├── build_frontend.bat
└── run_full_stack_windows.bat
```

## Requirements

- Windows 10/11 64-bit
- Python 3.13 (the uploaded environment uses Python 3.13.15)
- Node.js 20.19+ (or a current supported LTS release) and npm for the React frontend
- Internet access to reach Binance public endpoints and the configured AI providers

## 1. Install Node.js (frontend prerequisite)

Download the official Windows LTS installer: https://nodejs.org/en/download/

During installation, keep the option to add Node.js to PATH enabled. Close and reopen terminals, then verify:

```cmd
node --version
npm --version
```

Both commands must print version numbers. Node/npm are only needed to install/build/run React. The Python API can run without Node.

## 2. Set up the Python backend

Extract this project to `C:\Projects\crypto-ai-agent` (back up your existing folder first). In CMD or PowerShell:

```powershell
cd C:\Projects\crypto-ai-agent
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks local activation, use:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Alternatively, skip activation and invoke `.venv\Scripts\python.exe` directly.

You can also run `setup_windows.bat`, which performs the Python setup and installs frontend npm packages when Node.js is present.

## 3. Configure API keys

Edit `.env` in the project root. Keep keys only in this file; never put them in React source, screenshots, Git, or chat messages.

```env
XAI_API_KEY=your_xai_api_key
XAI_MODEL=grok-4.7
XAI_BASE_URL=https://api.grok.com/v1
XAI_ENABLE_WEB_SEARCH=true
XAI_ENABLE_X_SEARCH=true
XAI_MAX_TOOL_TURNS=4

OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-6.3-astra
OPENAI_BASE_URL=https://api.openai.com/v1
```

Provider key pages:

- xAI API console: https://console.x.ai/
- OpenAI API keys: https://platform.openai.com/api-keys
- OpenAI API billing: https://platform.openai.com/settings/organization/billing/overview

**Important billing distinction:** a ChatGPT Plus/Pro subscription does not include OpenAI API usage for this application. API usage is billed separately through the OpenAI API platform. Grok API access is also separate from a consumer Grok/X subscription. Check each provider's current API pricing and account access before enabling automated scans.

The project defaults to the currently documented model IDs `grok-4.7` and `gpt-6.3-astra`, with the Grok inference endpoint at `https://api.grok.com/v1`; model IDs can be changed in `.env` to another model enabled for your API account. Model availability can change and provider account permissions apply.

## 4. Start backend and frontend

### Option A — two terminals (recommended for development)

Terminal 1 — backend:

```powershell
cd C:\Projects\crypto-ai-agent
.\.venv\Scripts\Activate.ps1
.\run_windows.bat
```

Backend URLs:

- API: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

Terminal 2 — React:

```powershell
cd C:\Projects\crypto-ai-agent\frontend
npm install
npm run dev
```

React app: http://127.0.0.1:5173

### Option B — launch both windows

Double-click `run_full_stack_windows.bat` after setup. It opens separate backend and frontend terminals.

### Option C — serve React from FastAPI

Build the frontend once:

```powershell
cd C:\Projects\crypto-ai-agent
.\build_frontend.bat
```

Then run `run_windows.bat` and open http://127.0.0.1:8000. FastAPI serves the built React app from `frontend/dist` when that folder exists.

## Validation

- Backend unit tests cover risk-level validation, calibrated ML output, market-data caching, mocked Grok/OpenAI response handling, SQLite history, and the complete FastAPI analysis response shape.
- `python -m compileall -q app tests` and the Vite production build are used for syntax/build checks.
- Provider tests use mocked responses. Live Binance, Grok, and OpenAI calls require network access and valid provider/model access in `.env`; model availability is account-dependent.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Backend health |
| GET | `/api/v1/config/status` | Provider configuration status (never returns keys) |
| POST | `/api/v1/analyze` | Analyze multiple symbols in one request |
| GET | `/api/v1/analyze?symbol=BTC/USDT&timeframe=15m&limit=500` | Backwards-compatible single-symbol analysis |
| GET | `/api/v1/market/ticker?symbol=BTC/USDT` | Public ticker snapshot |
| GET | `/api/v1/history?limit=40` | Recent SQLite history |
| GET | `/api/v1/history/{id}` | Full saved analysis |
| DELETE | `/api/v1/history/{id}` | Delete one history item |
| DELETE | `/api/v1/history` | Clear all local analysis history |

Example POST body:

```json
{
  "symbols": ["BTC/USDT", "ETH/USDT", "SOL/USDT"],
  "timeframe": "15m",
  "candle_limit": 500,
  "news_lookback_hours": 24,
  "news_max_items": 8,
  "include_grok": true,
  "include_openai": true,
  "account_equity_usdt": 500,
  "risk_per_trade_pct": 1
}
```

## How each service works

1. `binance_service.py` downloads public USD-M Futures candles and the latest public ticker. The latest ticker trade is used as the live reference price for the proposed setup; candle history is used for indicators.
2. `market_data_service.py` runs blocking exchange calls off the async event loop, coalesces concurrent duplicate requests, and briefly caches public ticker/candle snapshots.
3. `indicators.py` calculates technical indicators and a transparent rule-based technical bias.
4. `ml_service.py` fits a logistic-regression direction model, calibrates on a later time window, and reports performance on a still-later holdout with boundary samples purged. The direction probability does not represent a profitable-trade probability.
5. `sentiment_service.py` asks Grok to search for recent online news and public X discussion and return sentiment, headline summaries and source links. The lookback window is included in the research instructions; X Search is date-bounded by UTC day and then filtered by timestamp in the prompt. Web search coverage and publication timestamps are not guaranteed to be complete. X Search has usage-based charges per fetched post/profile as well as model token costs; `XAI_MAX_TOOL_TURNS` limits search turns.
6. `ai_decision_service.py` sends all available context to OpenAI through the Responses API and requests a strict JSON decision.
7. `risk_service.py` rejects malformed setups, enforces LONG/SHORT level ordering and a configured minimum first-target R:R, and optionally estimates position size from equity and risk percentage.
8. `history_service.py` stores each successful asset analysis in `data/analysis_history.sqlite3`.

## Provider usage

The React interface analyzes one symbol per request; the API continues to support batched symbols for compatible clients. Each requested asset may make one Grok request and one OpenAI request, in addition to public Binance requests. Monitor provider usage and pricing before running repeated analyses.

## Validation and limitations

- `LONG` / `SHORT` are research labels. No order execution is available.
- OpenAI's confidence is subjective evidence-strength, not the probability a trade wins.
- The ML output is a calibrated next-candle direction estimate, not a proven predictive edge or profitable-trade probability.
- Grok web/X search is not an archival, exhaustive news database. Check sources and dates before relying on a headline.
- Entry, stop and target levels are AI-generated from the supplied price/ATR context and are risk-validated for basic arithmetic/order. They are not guaranteed fills or profitable levels.
- Estimated position size excludes exchange fees, slippage, funding, leverage and contract constraints.
- No historical backtest, walk-forward optimization, paper-trading simulator, execution engine, portfolio correlation model or liquidation-price model is included in this version.
- Never send exchange API secrets or enable trade permissions for this research-only project.

## Basic checks

```powershell
.\.venv\Scripts\python.exe -m compileall app
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

For React production build:

```powershell
cd frontend
npm install
npm run build
```
