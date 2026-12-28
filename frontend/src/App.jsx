import { useCallback, useEffect, useState } from 'react'

const QUICK_SYMBOLS = ['BTC', 'ETH', 'SOL', 'LINK']
const ASSET_NAMES = {
  ADA: 'Cardano', AVAX: 'Avalanche', BNB: 'BNB', BTC: 'Bitcoin',
  DOGE: 'Dogecoin', DOT: 'Polkadot', ETH: 'Ethereum', LINK: 'Chainlink',
  SOL: 'Solana', XRP: 'XRP',
}

async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  })
  const contentType = response.headers.get('content-type') || ''
  const body = contentType.includes('application/json') ? await response.json() : await response.text()
  if (!response.ok) {
    const message = typeof body === 'object' ? (body.detail || JSON.stringify(body)) : body
    throw new Error(message || `Request failed (${response.status})`)
  }
  return body
}

function formatPrice(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—'
  return Number(value).toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: Number(value) >= 1000 ? 2 : Number(value) >= 1 ? 4 : 7,
  })
}

function formatPercent(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—'
  const number = Number(value)
  return `${number > 0 ? '+' : ''}${number.toFixed(2)}%`
}

function formatUsdt(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—'
  return Number(value).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 4 })
}

function formatQuantity(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—'
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: 8 })
}

function formatDate(value) {
  if (!value) return '—'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString()
}

function formatTime(value) {
  if (!value) return 'Waiting for first update'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? 'Waiting for first update' : date.toLocaleTimeString()
}

function cleanList(value) {
  return Array.isArray(value) ? value.filter(Boolean) : []
}

function assetName(symbol) {
  const base = symbol.replace('/USDT', '')
  return ASSET_NAMES[base] || base
}

function normalizeSymbol(value) {
  let symbol = value.trim().toUpperCase().replace(/\s/g, '')
  if (/^[A-Z0-9]{5,24}$/.test(symbol) && symbol.endsWith('USDT')) {
    symbol = `${symbol.slice(0, -4)}/USDT`
  } else if (/^[A-Z0-9]{2,20}$/.test(symbol)) {
    symbol = `${symbol}/USDT`
  }
  if (!/^[A-Z0-9]{2,20}\/USDT$/.test(symbol)) {
    throw new Error('Enter one Binance USDⓈ-M symbol, for example BTC, BTCUSDT, or BTC/USDT.')
  }
  return symbol
}

function normalizeSymbolOrEmpty(value) {
  try { return normalizeSymbol(value) }
  catch { return '' }
}

function Pill({ children, tone = 'neutral' }) {
  return <span className={`pill ${tone}`}>{children}</span>
}

function Metric({ label, value, note, tone }) {
  return (
    <div className="overview-metric">
      <span>{label}</span>
      <strong className={tone || ''}>{value ?? '—'}</strong>
      {note && <small>{note}</small>}
    </div>
  )
}

function ListBlock({ title, items, empty = 'No items reported.' }) {
  const list = cleanList(items)
  return (
    <div className="list-block">
      <h4>{title}</h4>
      {list.length
        ? <ul>{list.map((item, index) => <li key={`${item}-${index}`}>{item}</li>)}</ul>
        : <p className="muted">{empty}</p>}
    </div>
  )
}

function Indicator({ label, value }) {
  return <div className="indicator"><span>{label}</span><strong>{value ?? '—'}</strong></div>
}

function PositionCostCalculator({ price, assetSymbol }) {
  const [margin, setMargin] = useState('')
  const [leverage, setLeverage] = useState('')
  const [feeRate, setFeeRate] = useState('0.05')

  const marginUsdt = Number(margin)
  const leverageValue = Number(leverage)
  const feePercent = Number(feeRate)
  const canCalculate = Number.isFinite(price) && price > 0
    && Number.isFinite(marginUsdt) && marginUsdt > 0
    && Number.isFinite(leverageValue) && leverageValue >= 1 && leverageValue <= 125
    && feeRate.trim() !== '' && Number.isFinite(feePercent) && feePercent >= 0
  const notional = canCalculate ? marginUsdt * leverageValue : null
  const quantity = canCalculate ? notional / price : null
  const feePerSide = canCalculate ? notional * feePercent / 100 : null

  return (
    <details className="cost-calculator">
      <summary><span>Position & cost calculator</span><small>Estimate margin, position size and fees</small></summary>
      <div className="calculator-body">
        <div className="calculator-fields">
          <label><span>Margin <small>USDT collateral</small></span><input type="number" min="0.01" step="any" value={margin} onChange={(event) => setMargin(event.target.value)} placeholder="Enter margin" /></label>
          <label><span>Leverage <small>1x–125x</small></span><input type="number" min="1" max="125" step="1" value={leverage} onChange={(event) => setLeverage(event.target.value)} placeholder="Enter leverage" /></label>
          <label><span>Taker fee <small>per side, percent</small></span><input type="number" min="0" max="1" step="0.001" value={feeRate} onChange={(event) => setFeeRate(event.target.value)} /></label>
        </div>
        {canCalculate ? <div className="calculator-results">
          <div><span>Position value</span><strong>{formatUsdt(notional)} USDT</strong><small>Margin × leverage</small></div>
          <div><span>Estimated quantity ({assetSymbol})</span><strong>{formatQuantity(quantity)}</strong><small>At {formatPrice(price)} USDT</small></div>
          <div><span>Margin allocated</span><strong>{formatUsdt(marginUsdt)} USDT</strong><small>Collateral, not a fee</small></div>
          <div><span>Entry fee</span><strong>{formatUsdt(feePerSide)} USDT</strong><small>Estimated taker fee</small></div>
          <div><span>Exit fee</span><strong>{formatUsdt(feePerSide)} USDT</strong><small>Assumes unchanged position value</small></div>
          <div className="calculator-roundtrip"><span>Total fees (round trip)</span><strong>{formatUsdt(feePerSide * 2)} USDT</strong><small>Entry + estimated exit</small></div>
        </div> : <p className="calculator-empty">{price ? 'Enter a positive margin and leverage from 1x to 125x to calculate.' : 'Waiting for the live Binance price before calculating.'}</p>}
        <p className="calculator-note">Uses an editable 0.05% taker-fee estimate per side; your Binance tier, discounts and order type may change the actual fee. Binance leverage limits vary by contract and position size. Funding, slippage and price movement are excluded. Margin can be lost; this is an estimate only and places no order.</p>
      </div>
    </details>
  )
}

function AnalysisResults({ result }) {
  const ticker = result.ticker || {}
  const technical = result.technical || {}
  const indicators = result.indicators || {}
  const ml = result.ml || {}
  const news = result.sentiment || {}
  const decision = result.ai_decision || {}
  const action = decision.action || 'WAIT'
  const targets = cleanList(decision.take_profits)
  const percentChange = result.price_change_24h_pct

  return (
    <div className="results-stack">
      <section className="result-section">
        <div className="section-heading">
          <div><span className="eyebrow">01 / MARKET OVERVIEW</span><h2>{assetName(result.symbol)}<span className="symbol-quote"> · {result.symbol.replace('/USDT', '')}/USDT</span></h2></div>
          <Pill tone={technical.bias}>{technical.market_trend || technical.bias || 'Market'}</Pill>
        </div>
        <div className="overview-grid">
          <Metric label="Current price" value={`${formatPrice(result.latest_price)} USDT`} note="Binance USDⓈ-M" />
          <Metric label="24h change" value={formatPercent(percentChange)} tone={Number(percentChange) >= 0 ? 'positive' : 'negative'} />
          <Metric label="24h trading volume" value={ticker.quote_volume != null ? `${formatPrice(ticker.quote_volume)} USDT` : '—'} />
          <Metric label="Market direction" value={technical.market_trend || technical.bias || '—'} note={`Technical bias: ${technical.bias || '—'}`} />
        </div>
        <p className="source-line">Price source: {result.market_price_source || 'Binance'} · Candle: {formatDate(result.candle_time_utc)}</p>
      </section>

      <section className="result-section">
        <div className="section-heading"><div><span className="eyebrow">02 / GROK RESEARCH</span><h2>News & sentiment</h2></div><Pill tone={news.available ? news.sentiment : 'unavailable'}>{news.available ? news.sentiment : 'Unavailable'}</Pill></div>
        {news.summary && <p className="section-summary">{news.summary}</p>}
        {!news.available && <div className="notice">{news.message || news.error || 'Grok news analysis was unavailable for this run.'}</div>}
        {news.available && <div className="sentiment-row"><span>News sentiment</span><strong>{news.sentiment_score != null ? `${Number(news.sentiment_score).toFixed(2)} / 1` : '—'}</strong></div>}
        <div className="two-column">
          <ListBlock title="Bullish factors" items={news.bullish_factors} />
          <ListBlock title="Bearish factors" items={news.bearish_factors} />
        </div>
        {!!news.events?.length && <div className="news-subsection"><h3>Events to watch</h3><div className="news-list">{news.events.map((event, index) => (
          <article className="news-item" key={`${event.name}-${index}`}><div className="news-item-heading"><strong>{event.name}</strong><Pill tone={event.direction}>{event.impact} impact</Pill></div><p>{event.summary}</p><small>{event.date} · {event.direction}</small></article>
        ))}</div></div>}
        <div className="news-subsection"><h3>Latest relevant news</h3>
          {news.news_items?.length ? <div className="news-list">{news.news_items.map((item, index) => (
            <article className="news-item" key={`${item.url || item.title}-${index}`}>
              <div className="news-item-heading"><strong>{item.url ? <a href={item.url} target="_blank" rel="noreferrer">{item.title}</a> : item.title}</strong><Pill tone={item.direction}>{item.impact}</Pill></div>
              <p>{item.summary}</p><small>{item.source} · {item.published_at}</small>
            </article>
          ))}</div> : <p className="muted">No relevant news items were returned.</p>}
        </div>
        {!!news.data_limitations?.length && <ListBlock title="Research limitations" items={news.data_limitations} />}
        {!!news.citations?.length && <p className="source-line">Sources: {news.citations.slice(0, 5).map((source, index) => <a href={source.url} target="_blank" rel="noreferrer" key={source.url}>[{index + 1}]</a>)}</p>}
      </section>

      <section className="result-section">
        <div className="section-heading"><div><span className="eyebrow">03 / INDEPENDENT MODEL</span><h2>Machine-learning analysis</h2></div><Pill tone={ml.available ? ml.direction : 'unavailable'}>{ml.available ? ml.direction : 'Unavailable'}</Pill></div>
        {ml.available
          ? <div className="model-summary">
            <div className="model-probability"><span>Calibrated next-candle direction</span><strong>{(Number(ml.probability_up) * 100).toFixed(1)}% up</strong><small>Model confidence: {(Number(ml.model_confidence) * 100).toFixed(1)}%</small></div>
            <div className="model-validation"><strong>Out-of-sample validation</strong><span>Accuracy {ml.holdout_accuracy != null ? `${(Number(ml.holdout_accuracy) * 100).toFixed(1)}%` : '—'}</span><span>Balanced accuracy {ml.holdout_balanced_accuracy != null ? `${(Number(ml.holdout_balanced_accuracy) * 100).toFixed(1)}%` : '—'}</span><span>Brier score {ml.holdout_brier_score ?? '—'}</span><small>{ml.validation_method}</small></div>
          </div>
          : <div className="notice">{ml.message || 'The model could not produce a validated estimate for this market.'}</div>}
        <p className="caution">{ml.warning || 'Model direction estimates are uncertain and are not a profitable-trade probability.'}</p>
        <div className="subheading-row"><h3>Technical indicators</h3><span>{technical.market_trend || 'Trend unavailable'}</span></div>
        <div className="indicator-grid">
          <Indicator label="RSI (14)" value={formatPrice(indicators.rsi_14)} />
          <Indicator label="MACD" value={formatPrice(indicators.macd)} />
          <Indicator label="EMA 20" value={formatPrice(indicators.ema_20)} />
          <Indicator label="EMA 50" value={formatPrice(indicators.ema_50)} />
          <Indicator label="EMA 200" value={formatPrice(indicators.ema_200)} />
          <Indicator label="SMA 20" value={formatPrice(indicators.sma_20)} />
          <Indicator label="ATR (14)" value={formatPrice(indicators.atr_14)} />
          <Indicator label="Volatility (20)" value={indicators.volatility_20_pct != null ? `${Number(indicators.volatility_20_pct).toFixed(2)}%` : '—'} />
          <Indicator label="Volume vs 20 avg" value={indicators.volume_ratio_20 != null ? `${Number(indicators.volume_ratio_20).toFixed(2)}×` : '—'} />
          <Indicator label="Support" value={formatPrice(technical.support_resistance?.recent_support)} />
          <Indicator label="Resistance" value={formatPrice(technical.support_resistance?.recent_resistance)} />
          <Indicator label="10-candle momentum" value={formatPercent(technical.momentum_10_pct)} />
        </div>
        <ListBlock title="Technical signals" items={technical.factors} />
      </section>

      <section className="result-section final-section">
        <div className="section-heading"><div><span className="eyebrow">04 / CONSOLIDATED EVALUATION</span><h2>OpenAI final assessment</h2></div><Pill tone={action.toLowerCase()}>{action}</Pill></div>
        <p className="section-summary">{decision.summary || 'No final assessment was returned.'}</p>
        {!decision.available && <div className="notice">{decision.summary || 'OpenAI was unavailable. No trade setup is provided.'}</div>}
        <div className="trade-grid">
          <Metric label="Entry range" value={decision.entry_zone_low != null ? `${formatPrice(decision.entry_zone_low)} – ${formatPrice(decision.entry_zone_high)}` : '—'} />
          <Metric label="Stop loss" value={formatPrice(decision.stop_loss)} />
          <Metric label="Risk / reward" value={decision.risk_reward != null ? `1 : ${Number(decision.risk_reward).toFixed(2)}` : '—'} />
          <Metric label="Subjective AI confidence" value={decision.confidence != null ? `${(Number(decision.confidence) * 100).toFixed(0)}%` : '—'} note="Evidence strength, not win probability" />
        </div>
        <div className="targets">
          <h3>Potential take-profit levels</h3>
          {targets.length ? <div className="target-grid">{targets.slice(0, 3).map((target, index) => <div className="target" key={`${target.price}-${index}`}><span>TP {index + 1}</span><strong>{formatPrice(target.price)}</strong><small>{target.rationale}</small></div>)}</div> : <p className="muted">No validated entry or target levels. WAIT is intentional when evidence is incomplete or conflicting.</p>}
        </div>
        <div className="probability-note"><strong>Statistical probability of a profitable trade: Not available</strong><span>No validated strategy backtest supports a win-probability estimate. The ML direction probability and AI confidence are different measures.</span></div>
        <div className="two-column evaluation-lists">
          <ListBlock title="Conditions supporting the view" items={decision.bullish_factors} />
          <ListBlock title="Major risks" items={[...cleanList(decision.bearish_factors), ...cleanList(decision.risk_flags)]} />
        </div>
        {decision.invalidation && <div className="invalidation"><strong>Invalidation conditions</strong><p>{decision.invalidation}</p></div>}
        {!!decision.catalysts?.length && <ListBlock title="Potential catalysts" items={decision.catalysts} />}
        {['LONG', 'SHORT'].includes(action) && <div className="risk-sizing">
          <strong>{result.risk_sizing?.risk_amount_usdt != null ? 'Optional position-size estimate' : 'Position-size method'}</strong>
          {result.risk_sizing?.risk_amount_usdt != null
            ? <span>{formatPrice(result.risk_sizing.risk_amount_usdt)} USDT risk · {result.risk_sizing.estimated_quantity_base_asset} base units · {formatPrice(result.risk_sizing.estimated_notional_usdt)} USDT notional</span>
            : <span>Absolute size not calculated because account equity was not provided. Configured risk budget: {result.risk_sizing?.risk_per_trade_pct ?? 1}% of equity.</span>}
          <small>{result.risk_sizing?.note || 'Position sizing is illustrative and excludes fees, slippage, funding, leverage, and contract constraints.'}</small>
        </div>}
        <p className="caution">{result.disclaimer || 'Research only; not financial advice. No trades are executed.'}</p>
      </section>
    </div>
  )
}

function App() {
  const [symbol, setSymbol] = useState('BTC')
  const [health, setHealth] = useState('checking')
  const [config, setConfig] = useState(null)
  const [result, setResult] = useState(null)
  const [ticker, setTicker] = useState(null)
  const [tickerError, setTickerError] = useState('')
  const [lastRun, setLastRun] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const loadMeta = useCallback(async () => {
    try {
      const response = await request('/health')
      const status = await request('/api/v1/config/status')
      setHealth(response.status === 'ok' ? 'online' : 'offline')
      setConfig(status)
    } catch {
      setHealth('offline')
      setConfig(null)
    }
  }, [])

  useEffect(() => { loadMeta() }, [loadMeta])

  useEffect(() => {
    let active = true
    let inFlight = false
    let normalized
    try {
      normalized = normalizeSymbol(symbol)
    } catch (err) {
      setTicker(null)
      setTickerError(err.message)
      return () => { active = false }
    }

    setTicker(null)
    setTickerError('')
    const refreshTicker = async () => {
      if (inFlight) return
      inFlight = true
      try {
        const latest = await request(`/api/v1/market/ticker?symbol=${encodeURIComponent(normalized)}`)
        if (active) {
          setTicker(latest)
          setTickerError('')
        }
      } catch (err) {
        if (active) setTickerError(err.message || 'Live price is temporarily unavailable.')
      } finally {
        inFlight = false
      }
    }

    let intervalId
    const initialRequestId = window.setTimeout(() => {
      refreshTicker()
      intervalId = window.setInterval(refreshTicker, 5000)
    }, 300)
    return () => {
      active = false
      window.clearTimeout(initialRequestId)
      window.clearInterval(intervalId)
    }
  }, [symbol])

  const runAnalysis = async (value = symbol) => {
    if (loading) return
    setError('')
    let normalized
    try { normalized = normalizeSymbol(value) }
    catch (err) { setError(err.message); return }
    setSymbol(normalized.replace('/USDT', ''))
    setLoading(true)
    try {
      const response = await request('/api/v1/analyze', {
        method: 'POST',
        body: JSON.stringify({
          symbols: [normalized],
          timeframe: '15m',
          candle_limit: 500,
          news_lookback_hours: 24,
          news_max_items: 8,
          include_grok: true,
          include_openai: true,
        }),
      })
      const item = response.results?.[0]
      if (!item || item.status !== 'ok') throw new Error(item?.error || response.failures?.[0]?.error || 'No analysis result was returned.')
      setResult(item)
      setLastRun(response.created_at_utc || item.analyzed_at_utc)
    } catch (err) {
      setError(err.message || 'Analysis failed. Check the backend connection and try again.')
    } finally {
      setLoading(false)
    }
  }

  const submit = (event) => {
    event.preventDefault()
    runAnalysis()
  }

  const currentPair = normalizeSymbolOrEmpty(symbol)

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" onClick={(event) => { event.preventDefault(); setResult(null) }}>
          <span className="brand-mark">P</span><span><strong>Prime Edge Crypto</strong><small>Independent market research</small></span>
        </a>
        <div className="connection-status"><i className={`connection-dot ${health}`} />{health === 'online' ? 'API connected' : health === 'offline' ? 'Backend unavailable' : 'Connecting…'}</div>
      </header>

      <main className="page-content">
        <section className="hero">
          <span className="eyebrow">MARKET RESEARCH, SIMPLIFIED</span>
          <h1>Clarity for your next market decision.</h1>
          <p>One asset. Multiple independent signals. A measured final assessment.</p>
          <form className="search-form" onSubmit={submit}>
            <label className="search-box">
              <span className="search-symbol">⌕</span>
              <input aria-label="Cryptocurrency symbol" value={symbol} onChange={(event) => setSymbol(event.target.value)} placeholder="Enter cryptocurrency (BTC, ETH, SOL...)" autoComplete="off" disabled={loading} />
              <span className="search-quote">/ USDT</span>
            </label>
            <button type="submit" className="analyze-button" disabled={loading || health === 'offline'}>
              {loading ? <><span className="spinner" />Analyzing…</> : <>Analyze <span aria-hidden="true">→</span></>}
            </button>
          </form>
          <div className="live-price-card" aria-live="polite">
            <div className="live-price-main">
              <span className="live-price-label"><i className={`live-dot ${ticker?.symbol === currentPair ? 'active' : ''}`} />BINANCE USDⓈ-M · LIVE PRICE</span>
              <strong>{ticker?.symbol === currentPair ? `${formatPrice(ticker.last)} USDT` : '—'}</strong>
              <span className={`live-change ${Number(ticker?.percentage) >= 0 ? 'positive' : 'negative'}`}>
                {ticker?.symbol === currentPair ? `${formatPercent(ticker.percentage)} · 24h` : tickerError || 'Fetching current market price…'}
              </span>
            </div>
            <div className="live-price-meta"><span>Refreshes every 5 seconds</span><small>Updated {formatTime(ticker?.symbol === currentPair ? ticker.timestamp : null)}</small></div>
          </div>
          <PositionCostCalculator assetSymbol={currentPair.split('/')[0]} price={ticker?.symbol === currentPair ? Number(ticker.last) : null} />
          <div className="quick-picks"><span>Select</span>{QUICK_SYMBOLS.map((item) => <button type="button" key={item} onClick={() => setSymbol(item)} disabled={loading}>{item}</button>)}</div>
          <div className="provider-status">
            <span><i className="status-dot online" />Binance market data</span>
            <span><i className={`status-dot ${config?.grok?.configured ? 'online' : 'missing'}`} />Grok research</span>
            <span><i className={`status-dot ${config?.openai?.configured ? 'online' : 'missing'}`} />OpenAI assessment</span>
          </div>
        </section>

        {error && <div className="error-banner" role="alert"><span>{error}</span><button type="button" onClick={() => setError('')} aria-label="Dismiss error">×</button></div>}

        {loading && <section className="loading-panel" aria-live="polite"><span className="large-spinner" /><div><strong>Building your market analysis</strong><p>Fetching Binance data while Grok research and ML analysis run.</p></div></section>}

        {!loading && !result && <section className="welcome-panel"><div className="welcome-icon">✳</div><h2>Your market overview starts here.</h2><p>Enter a symbol to review live market conditions, independent technical and news analysis, and a risk-aware AI assessment.</p><span>Analysis-only · No trades are placed</span></section>}

        {!loading && result && <div className="analysis-content">
          <div className="analysis-heading"><div><span className="eyebrow">ANALYSIS REPORT</span><h2>{result.symbol.replace('/USDT', '')} <span>/ USDT</span></h2></div><div className="analysis-meta"><span>Last analysis</span><strong>{formatDate(lastRun)}</strong></div></div>
          <AnalysisResults result={result} />
        </div>}

        <footer className="page-footer">
          <span><span className="footer-dot" />{config?.grok?.configured ? `Grok · ${config.grok.model}` : 'Grok · not configured'} <b>·</b> {config?.openai?.configured ? `OpenAI · ${config.openai.model}` : 'OpenAI · not configured'}</span>
          <span>© 2026 Prime Edge Crypto. All rights reserved.</span>
        </footer>
      </main>
    </div>
  )
}

export default App
