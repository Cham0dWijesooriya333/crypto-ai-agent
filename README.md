# Prime Edge Crypto

A local, research-only crypto market analysis application. Enter a Binance USD-M symbol and optionally select several assets to compare market overview, news research, machine-learning context, order flow, and final AI assessment. It combines:

- **Binance USD-M Futures public market data** via CCXT (no Binance API key and no trade permissions).
- **Technical analysis**: RSI, MACD, EMA 9/20/21/50/200, SMA, ATR, Bollinger Bands, ADX, volume, momentum, volatility, and recent support/resistance.
- **ML analysis**: calibrated technical direction estimates and optional historical news, announcement, event-sensitivity, and order-flow models. Outputs remain unavailable until enough correctly timestamped labeled examples exist. Chronological training uses label-boundary purging; directional probabilities are not probabilities of profitable trades.
- **Multi-source news**: RSS feeds, GDELT, CryptoPanic, Binance announcements, and CoinMarketCal where configured. Every record retains source, URL, and publication/event timestamps separately. Old or undated feed stories are not shown as recent. FinBERT is an optional sentiment classifier, not a directional model.
- **Order flow**: Binance-native aggTrade delta, cumulative delta, book depth, open interest, funding, and long/short account ratio; optional CoinGlass metrics remain separately identified as aggregated data. Resting depth is not executed flow.
- **Grok research and final assessment**: xAI Responses API at `https://api.x.ai/v1/responses`, with web search and optional X search for cited current news; a second structured Grok response evaluates the combined 15m/1h/4h technical data, ML output, and news before Python risk validation.
- **React interface**: multi-asset reports, provider/source health, timestamped news and events, order-flow metrics, independent model coverage, SQLite history/outcomes, and a Binance price refreshed every five seconds. The optional margin/leverage calculator shows notional, estimated quantity, and estimated taker fees; it does not place orders.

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
│       ├── history_service.py
│       ├── background_collection.py
│       ├── news/                   # Provider collectors, normalization, FinBERT
│       ├── orderflow/              # Binance streams/REST and optional CoinGlass
│       └── prediction/             # Calibrated models, ensemble, outcomes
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
- Optional: `pip install -r requirements-ml.txt` for local FinBERT sentiment (downloads the configured model on first use)
- Optional provider keys: CryptoPanic, CoinMarketCal, and CoinGlass. Their plans/quotas determine whether the related source is available.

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

To enable local FinBERT classification, install the optional extra in the active environment:

```powershell
python -m pip install -r requirements-ml.txt
```

You can also run `setup_windows.bat`, which performs the Python setup and installs frontend npm packages when Node.js is present.

## 3. Configure API keys

Edit `.env` in the project root. Keep keys only in this file; never put them in React source, screenshots, Git, or chat messages.

```env
XAI_API_KEY=your_xai_api_key
XAI_MODEL=grok-4.7
XAI_ENABLE_WEB_SEARCH=true
XAI_ENABLE_X_SEARCH=true
XAI_MAX_TOOL_TURNS=4
XAI_MAX_RETRIES=2
```

The optional-provider variables and collection intervals are listed in `.env.example`. The backend exposes only whether a provider is configured; it never returns provider keys.

Provider key pages:

- xAI API console: https://console.x.ai/
Grok API access and billing are separate from consumer subscriptions. The Responses API endpoint is fixed to the official `https://api.x.ai/v1/responses` endpoint to prevent accidentally sending credentials to another provider. `XAI_MODEL` is configurable; verify that your account has access to the selected model and search tools.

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

- Backend unit tests cover risk-level validation, calibrated ML output, market-data caching, mocked Grok Responses requests and outputs, SQLite history, source normalization, order-flow formulas, and the complete FastAPI analysis response shape.
- `python -m compileall -q app tests` and the Vite production build are used for syntax/build checks.
- Provider tests use mocked responses. Live Binance and Grok calls require network access and valid `XAI_API_KEY` / model access in `.env`.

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
| GET | `/api/v1/predictions/outcomes?symbol=BTC/USDT` | Matured outcomes and measured directional accuracy (not win rate) |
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
  "account_equity_usdt": 500,
  "risk_per_trade_pct": 1
}
```

## How each service works

1. `binance_service.py` downloads public USD-M Futures candles and the latest public ticker. The latest ticker trade is used as the live reference price for the proposed setup; completed candle history is used for indicators and model labels.
2. `market_data_service.py` runs blocking exchange calls off the async event loop, coalesces concurrent duplicate requests, and briefly caches public ticker/candle snapshots.
3. `indicators.py` calculates technical indicators and a transparent rule-based technical bias.
4. `ml_service.py` fits a logistic-regression direction model, calibrates on a later time window, and reports performance on a still-later holdout with boundary samples purged. The direction probability does not represent a profitable-trade probability.
5. `news/` collects external feeds/APIs concurrently, normalizes and deduplicates records, and retains separate publication and scheduled-event dates. FinBERT is optional. A provider with missing credentials, errors, or no usable records is reported as unavailable; source records are never substituted with synthetic news.
6. `orderflow/` combines Binance USD-M public REST data with correctly routed public market/depth WebSockets. The depth stream requires a REST snapshot and sequence continuity; REST remains available while streams initialize. CoinGlass results have their own provenance and may be restricted by plan.
7. `prediction/` trains models only from matured labeled history. Technical signals use chronological train/calibration/holdout splits; historical news models align publication-time features to later completed candle outcomes. Insufficient samples, unavailable FinBERT features, and untrained announcement/event/order-flow models are reported as unavailable instead of guessed.
8. `sentiment_service.py` asks Grok to search for recent online news and public X discussion and return sentiment, headline summaries and source links. The lookback window is included in the research instructions; X Search is date-bounded by UTC day and then filtered by timestamp in the prompt. Web search coverage and publication timestamps are not guaranteed to be complete. X Search may incur usage-based charges; `XAI_MAX_TOOL_TURNS` limits search turns.
9. `ai_decision_service.py` sends the current ticker, recent OHLCV, multi-timeframe indicators, ML validation, collected news, order flow, and risk constraints to Grok Responses API structured output. Grok can use configured web/X tools for corroboration.
10. `risk_service.py` independently rejects malformed setups, enforces LONG/SHORT level ordering, positive risk/reward, ATR distance limits, and configured minimum first-target R:R before saving the decision.
11. `history_service.py` stores analyses, sourced news, order-flow snapshots, model predictions, training samples, and matured outcomes in `data/analysis_history.sqlite3`; startup adds missing outcome columns without deleting older analysis JSON records.

## Provider usage

The React interface can analyze up to eight symbols in one request; each asset is evaluated independently with bounded concurrency. Each successful asset normally uses two Grok requests (news research, then a final structured decision with the combined evidence and configured search tools), plus public Binance/provider requests. The response and dashboard show token usage, request duration, status and provider-reported cost when available. No cost is estimated when Grok does not report it.

## Validation and limitations

- `LONG` / `SHORT` are research labels. No order execution is available.
- Grok's confidence is subjective evidence-strength, not the probability a trade wins.
- Model output is a calibrated direction or event-sensitivity estimate only when training and validation data are sufficient. It is not a proven predictive edge or profitable-trade probability. Event, announcement, and order-flow models may remain unavailable until sufficient outcome-labeled history has accumulated.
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
