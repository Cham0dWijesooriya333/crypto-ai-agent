# Prime Edge Crypto

A local, research-only crypto market analysis application. Enter a cryptocurrency to view concise technical and news-based direction estimates, then review sourced news and market-impact context. The API also supports multi-asset analysis, order-flow research, and optional AI assessment. It combines:

- **Binance USD-M Futures public market data** via CCXT (no Binance API key and no trade permissions).
- **Technical analysis**: RSI, MACD, EMA 9/20/21/50/200, SMA, ATR, Bollinger Bands, ADX, volume, momentum, volatility, and recent support/resistance.
- **ML analysis**: calibrated technical direction estimates and optional historical news, announcement, event-sensitivity, and order-flow models. Outputs remain unavailable until enough correctly timestamped labeled examples exist. Chronological training uses label-boundary purging; directional probabilities are not probabilities of profitable trades.
- **Independent public-source scan**: five keyless primary RSS feeds (CoinDesk, Cointelegraph, Decrypt, The Block and CryptoSlate), plus GDELT, SEC and Federal Reserve context, public Binance announcements, Alternative.me and DefiLlama. RSS feeds are fetched independently, parsed with `feedparser`, cached, normalized to UTC and deduplicated. A 72-hour primary window extends to seven days when recent matching stories are sparse. Public requests have bounded total timeouts (`NEWS_PROVIDER_TIMEOUT_SECONDS`, with a shorter `NEWS_GDELT_TIMEOUT_SECONDS`) so a stalled source cannot keep a scan loading indefinitely. Per-source status differentiates successful empty searches, disabled or key-required optional providers, timeouts, rate limits and invalid responses.
- **Local market/news context**: free VADER lexicon sentiment, Alternative.me Fear & Greed with its source timestamp, and DefiLlama network TVL where a verified network mapping exists. VADER is explicitly a text lexicon, not a financial ML prediction. FinBERT remains optional.
- **Order flow**: Binance-native aggTrade delta, cumulative delta, book depth, open interest, funding, and long/short account ratio; optional CoinGlass metrics remain separately identified as aggregated data. Resting depth is not executed flow.
- **Optional Grok research and final assessment**: xAI Responses API at `https://api.x.ai/v1/responses`, with web search and optional X search. The independent public-source scan, local sentiment, and ML predictions work without Grok. When Grok is configured for a full analysis, the final assessment receives the independently collected articles as evidence; the standalone news scan never calls Grok.
- **React interface**: compact single-asset analyzer, sentiment-separated news headlines, per-source health, timestamped market-impact cards, filters, and per-article historical ML estimates. Direction probabilities are withheld until validation data is sufficient; headline sentiment shares are not price probabilities.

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
│       ├── market_impact_service.py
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
- Optional: `pip install -r requirements-ml.txt` for FinBERT sentiment (downloads model weights on first use). Free VADER lexicon sentiment is included in the standard backend requirements and works without model downloads.
- Optional provider keys: CryptoPanic, CoinMarketCal, and CoinGlass. Their plans/quotas determine whether the related source is available. Grok API access can incur usage charges; public RSS, Binance public data, GDELT, Alternative.me, DefiLlama and VADER do not require paid API credentials.

## Architecture and technology stack

- **Backend:** Python, FastAPI, Pydantic Settings, CCXT, pandas, NumPy, scikit-learn, HTTPX, and SQLite.
- **Frontend:** React, Vite, and browser `fetch`; Vite proxies `/api` and `/health` to the local FastAPI server by default.
- **Analysis:** custom pandas-based technical indicators, chronological/calibrated scikit-learn predictions, independent news and order-flow collectors, and Python risk validation.
- **Persistence:** local SQLite analysis, source, model, and outcome history under `data/`.
- **LLM integration:** optional xAI/Grok through the Responses API using HTTPX. The OpenAI API is **not implemented**; existing `OPENAI_*` values in `.env` are ignored.

The default local setup needs no Binance key, LLM key, or paid subscription. LLM/provider features requiring keys remain unavailable until valid credentials and any provider access/credits are configured.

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
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

This preserves an existing `.env`; review `.env.example` and edit your existing local file as needed. Never copy keys into the frontend or commit them.

If PowerShell blocks local activation, use:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Alternatively, skip activation and invoke `.venv\Scripts\python.exe` directly.

To enable the larger optional FinBERT classifier instead of the default VADER lexicon, install the optional extra and set `FINBERT_ENABLED=true` in `.env`:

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

The backend exposes whether Grok is configured, but never returns provider keys. Grok requests use the fixed official `https://api.x.ai/v1/responses` endpoint; `XAI_BASE_URL` is not read. No Grok API key is included by default.

Other relevant settings in `.env.example`:

- `HOST`, `PORT`, and `APP_ENV` control the backend listener and development reload through `run_windows.bat`.
- `LOG_LEVEL` controls application/Uvicorn log verbosity.
- `CORS_ORIGINS` is a comma-separated list of browser origins allowed to call FastAPI.
- `VITE_API_BASE_URL` is blank for the local Vite proxy, which follows the backend `PORT` in the root `.env` (default `8000`). For separately hosted frontend/backend, set it to the backend origin and allow the frontend origin in `CORS_ORIGINS`.
- `BINANCE_MARKET_DATA_ENABLED` controls public, unauthenticated Binance ticker, candle, stream, and order-flow requests. Set it to `false` to disable those requests; Binance API keys are neither required nor used.
- `FINBERT_ENABLED` defaults to false; VADER is the free local sentiment default.
- The five primary RSS feeds are public and require no API keys. `NEWS_PROVIDER_TIMEOUT_SECONDS`, `NEWS_SOURCE_MAX_ARTICLES_PER_PROVIDER`, and `NEWS_COLLECTION_INTERVAL_SECONDS` control request limits and caching. CoinDesk or another publisher may temporarily rate-limit public requests; its per-source status will report that rather than treating it as an empty successful scan.
- `CRYPTOPANIC_ENABLED`, `COINMARKETCAL_ENABLED`, and `COINGLASS_ENABLED` default to false. These integrations are optional and do not block startup or the free RSS scan.
- The five `ENSEMBLE_WEIGHT_*` values and `ENSEMBLE_MINIMUM_COVERAGE` configure the coverage-aware ensemble.

The OpenAI API integration does not exist in this version: setting `OPENAI_API_KEY`, `OPENAI_MODEL`, or `OPENAI_BASE_URL` will not enable an OpenAI final assessment. No OpenAI SDK is installed or required. Grok and OpenAI API usage can incur charges; this project does not subscribe to either service or make a paid request unless a key is configured.

Asset names and common ticker aliases are built in (for example `Bitcoin`, `BTC`, and `XBT` resolve to `BTC/USDT`). To add aliases for a custom symbol, configure `ASSET_ALIASES_JSON` in `.env`, for example `ASSET_ALIASES_JSON={"ZEC":{"name":"Zcash","aliases":["zec"]}}`. Binance market requests still validate the resolved pair against the public USD-M market listing.

Provider key pages:

- xAI API console: https://console.x.ai/
Grok API access and billing are separate from consumer subscriptions. `XAI_MODEL` is configurable; verify that your account has access to the selected model and search tools.

## 4. Start backend and frontend

### Option A — two terminals (recommended for development)

Terminal 1 — backend:

```powershell
cd C:\Projects\crypto-ai-agent
.\run_windows.bat
```

The launcher reads `HOST`, `PORT`, `APP_ENV`, and `LOG_LEVEL` from `.env`. In development it enables reload.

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

- Backend unit tests cover risk-level validation, calibrated ML output, market-data caching, mocked Grok Responses requests and outputs, SQLite history, source normalization, order-flow formulas, and the FastAPI analysis and Market Impact response shapes.
- `python -m compileall -q app tests`, `python -m unittest discover -s tests -v`, and the Vite production build cover syntax, backend behavior, and frontend bundling.
- `python -m pip check` checks installed Python dependencies; `npm ls --depth=0` checks installed frontend dependencies.
- Provider tests use mocked responses only for isolated tests. Live Binance public ticker/candle calls require network access. Grok calls require a valid `XAI_API_KEY`, model access, and any required API credits; no live Grok request is implied by passing the mocked tests.
- A public ticker check can be performed without an API key or trading permissions: `http://127.0.0.1:8000/api/v1/market/ticker?symbol=BTC%2FUSDT`.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Backend health |
| GET | `/api/v1/config/status` | Provider configuration status (never returns keys) |
| GET | `/api/v1/news/scan?asset=Bitcoin&lookback_hours=72` | Independent public-source news and market-context scan; does not call Grok |
| GET | `/api/v1/market-impact/BTC?lookback_hours=168&limit=40` | Sourced news, per-source status, sentiment/impact summary, technical and historical per-article ML estimates |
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
  "news_lookback_hours": 72,
  "news_max_items": 8,
  "account_equity_usdt": 500,
  "risk_per_trade_pct": 1
}
```

## How each service works

1. `binance_service.py` downloads public USD-M Futures candles and the latest public ticker. The latest ticker trade is used as the live reference price for the proposed setup; completed candle history is used for indicators and model labels.
2. `market_data_service.py` runs blocking exchange calls off the async event loop, coalesces concurrent duplicate requests, and briefly caches public ticker/candle snapshots.
3. `indicators.py` calculates causal technical indicators and a transparent rule-based technical bias. Feature construction uses only the current and earlier completed candles; completed-candle structure levels avoid look-ahead.
4. `ml_service.py` fits a logistic-regression direction model, calibrates on a later time window, and reports performance on a still-later holdout with boundary samples purged. The technical horizon service compares logistic and hist-gradient candidates using expanding chronological log-loss folds inside the training partition, then calibrates on a separate partition and evaluates on an untouched holdout. The direction probability does not represent a profitable-trade probability.
5. `news/` concurrently scans the five primary public RSS feeds (CoinDesk, Cointelegraph, Decrypt, The Block and CryptoSlate), GDELT, SEC, Federal Reserve, Binance announcements, Alternative.me and DefiLlama, plus optional keyed providers. It normalizes and deduplicates records, matches asset names, supported aliases and cautious ticker mentions, and keeps asset-specific articles separate from broad market context. Sentiment is labeled as unknown when content is insufficient; impact and freshness are also surfaced with each article. `/api/v1/news/scan` provides the independent scan used for concise sentiment-separated headlines; `/api/v1/market-impact/{asset}` additionally combines the collected items with technical and historical per-article ML estimates. Neither endpoint calls Grok. VADER works locally; FinBERT is optional. Per-source statuses distinguish successful no-match scans from disabled/key-required providers and fetch errors.
6. `orderflow/` combines Binance USD-M public REST data with correctly routed public market/depth WebSockets. The depth stream requires a REST snapshot and sequence continuity; REST remains available while streams initialize. CoinGlass results have their own provenance and may be restricted by plan.
7. `prediction/` trains models only from matured labeled history. Technical signals use matching completed candle timeframes for `5m`, `15m`, `30m`, `1h`, `4h`, and `1d`, with chronological train/calibration/holdout splits and label-boundary purging. Historical news models align publication-time features to later completed candle outcomes. Insufficient samples, unavailable FinBERT features, and untrained announcement/event/order-flow models are reported as unavailable instead of guessed.
8. `sentiment_service.py` remains an optional Grok web/X news-research integration. It is not required for local VADER sentiment, source collection, or the news-price-impact model.
9. `ai_decision_service.py` remains the optional Grok decision integration. When configured, it receives the collected news alongside technical and model evidence; Python risk validation remains independent.
10. `risk_service.py` independently rejects malformed setups, enforces LONG/SHORT level ordering, positive risk/reward, ATR distance limits, and configured minimum first-target R:R before saving the decision.
11. `history_service.py` stores analyses, sourced news, order-flow snapshots, model predictions, training samples, and matured outcomes in `data/analysis_history.sqlite3`; startup adds missing outcome columns without deleting older analysis JSON records.

## Provider usage

The independent news scan uses no Grok requests and runs after an asset is entered, with a manual refresh available. The separate full analysis can make two Grok requests per asset when configured; API usage may be billable. The dashboard shows provider-reported usage and cost when available and does not invent an estimate.

| Integration | Access | Status in this project |
|---|---|---|
| Binance USD-M ticker, candles, order flow | Public endpoints; no key or trade permission | Implemented; live connectivity depends on network/provider availability |
| CoinDesk, Cointelegraph, Decrypt, The Block, CryptoSlate RSS | Public feeds; no key | Implemented with independent fetch/status; publisher availability and rate limits may vary |
| GDELT, SEC, Federal Reserve, Alternative.me, DefiLlama, Binance announcements | Public endpoints/feeds | Implemented; source availability may vary |
| VADER sentiment and scikit-learn models | Local open-source libraries | Implemented; historical models remain unavailable until validated training data is collected |
| FinBERT | Optional model download and local dependencies | Optional, off by default |
| CryptoPanic, CoinMarketCal, CoinGlass | Provider API key; account quota/pricing may apply | Optional and disabled by default; not required for news scans |
| xAI/Grok | xAI API key and model access; usage may be billed | Implemented, optional, and not live-verified without credentials |
| OpenAI | OpenAI API key and API access/credits | Not implemented; the app does not read or use `OPENAI_*` settings |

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
