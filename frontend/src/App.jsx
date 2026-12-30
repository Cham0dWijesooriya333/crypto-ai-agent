import { useCallback, useEffect, useState } from 'react'

const QUICK_SYMBOLS = ['BTC', 'ETH', 'SOL', 'BNB', 'XRP', 'DOGE', 'ADA', 'LINK', 'AVAX', 'DOT']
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

function StatusBadge({ status }) {
  const tone = ['available', 'ok', 'synchronized', 'validated', 'weighted_available', 'measured'].includes(status)
    ? 'online'
    : ['disabled', 'not_configured', 'insufficient_training_data', 'insufficient_coverage', 'no_items'].includes(status)
      ? 'missing'
      : 'warning'
  return <Pill tone={tone}>{String(status || 'unavailable').replaceAll('_', ' ')}</Pill>
}

function PredictionHorizon({ horizon, prediction }) {
  const probabilities = prediction?.probabilities
  const hasProbabilities = probabilities && Object.values(probabilities).some((value) => Number.isFinite(Number(value)))
  return (
    <div className="prediction-horizon">
      <div className="prediction-horizon-heading"><strong>{horizon}</strong><StatusBadge status={prediction?.status} /></div>
      {prediction?.available && hasProbabilities
        ? <div className="probability-bars">{Object.entries(probabilities).map(([label, value]) => (
          <div className="probability-row" key={label}>
            <span>{label}</span><div className="probability-track"><i style={{ width: `${Math.min(100, Math.max(0, Number(value) * 100))}%` }} /></div>
            <strong>{(Number(value) * 100).toFixed(1)}%</strong>
          </div>
        ))}</div>
        : <p className="muted">{prediction?.message || 'No validated prediction is available for this horizon.'}</p>}
      {prediction?.available && <small>{prediction.historical_samples ?? 0} matured samples · {prediction.holdout_accuracy != null ? `holdout accuracy ${(prediction.holdout_accuracy * 100).toFixed(1)}%` : 'holdout metrics unavailable'}</small>}
    </div>
  )
}

function ModelPredictionCard({ title, model, horizons }) {
  const predictions = model?.predictions || {}
  return (
    <article className="model-card">
      <div className="model-card-heading"><h3>{title}</h3><StatusBadge status={model?.status} /></div>
      <p>{model?.message || model?.warning || model?.interpretation || 'Probability outputs require historical labeled data and chronological validation.'}</p>
      <div className="prediction-horizons">
        {horizons.map((horizon) => <PredictionHorizon key={horizon} horizon={horizon} prediction={predictions[horizon]} />)}
      </div>
    </article>
  )
}

function MiniSeries({ values }) {
  const numeric = (Array.isArray(values) ? values : []).map(Number).filter(Number.isFinite)
  if (numeric.length < 2) return <p className="muted">A historical series is not available yet.</p>
  const min = Math.min(...numeric)
  const max = Math.max(...numeric)
  const points = numeric.map((value, index) => {
    const x = (index / (numeric.length - 1)) * 300
    const y = max === min ? 24 : 44 - ((value - min) / (max - min)) * 40
    return `${x},${y}`
  }).join(' ')
  return <svg className="mini-series" viewBox="0 0 300 48" role="img" aria-label="Recent metric series"><polyline points={points} /></svg>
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
  const collection = result.news_collection || {}
  const predictions = result.predictions || {}
  const orderflow = result.orderflow || {}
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
        <article className="news-item" key={`${event.name}-${index}`}><div className="news-item-heading"><strong>{event.name}</strong><Pill tone={event.direction}>{event.impact} impact</Pill></div><p>{event.summary}</p><small>Event date: {event.event_date} · {event.direction}</small></article>
        ))}</div></div>}
        <div className="news-subsection"><h3>Latest relevant news</h3>
          {news.news_items?.length ? <div className="news-list">{news.news_items.map((item, index) => (
            <article className="news-item" key={`${item.url || item.title}-${index}`}>
              <div className="news-item-heading"><strong>{item.url ? <a href={item.url} target="_blank" rel="noreferrer">{item.title}</a> : item.title}</strong><Pill tone={item.sentiment}>{item.impact}</Pill></div>
              <p>{item.summary}</p><p><strong>Relevance:</strong> {item.relevance}</p><small>{item.source} · Published: {item.published_at} · Event: {item.event_date}</small>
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
        {!!Object.keys(result.technical_by_timeframe || {}).length && <div className="news-subsection"><h3>Multi-timeframe technical view</h3><div className="timeframe-grid">{Object.entries(result.technical_by_timeframe).map(([timeframe, frame]) => <div className="timeframe-card" key={timeframe}><strong>{timeframe}</strong><span>Bias: {frame.assessment?.bias || '—'}</span><span>Trend: {frame.assessment?.market_trend || '—'}</span><span>RSI: {frame.indicators?.rsi_14 ?? '—'}</span><span>MACD: {frame.indicators?.macd ?? '—'}</span><span>ADX: {frame.indicators?.adx_14 ?? '—'}</span><span>ATR: {frame.indicators?.atr_14 ?? '—'}</span></div>)}</div></div>}
      </section>

      <section className="result-section">
        <div className="section-heading"><div><span className="eyebrow">04 / MULTI-SOURCE INTELLIGENCE</span><h2>News intelligence</h2></div><StatusBadge status={collection.sentiment_model?.status} /></div>
        <p className="section-summary">Independent RSS/API collection and local sentiment classification. FinBERT sentiment is not a price-direction probability.</p>
        <div className="source-status-grid">{(collection.source_status || []).map((source) => (
          <div className="source-status-card" key={source.source}><strong>{source.source}</strong><StatusBadge status={source.status} /><small>{source.article_count} records · retrieved {formatDate(source.retrieved_at_utc)}</small>{source.message && <small>{source.message}</small>}</div>
        ))}</div>
        <div className="news-subsection"><h3>Recent, timestamped market news</h3>
          {collection.recent_news?.length ? <div className="news-list">{collection.recent_news.map((item) => (
            <article className="news-item" key={item.article_id}>
              <div className="news-item-heading"><strong><a href={item.url} target="_blank" rel="noreferrer">{item.title}</a></strong><Pill tone={item.sentiment}>{item.sentiment}</Pill></div>
              <p>{item.description || 'No article description was supplied by this source.'}</p>
              <small>{item.source} · Published {formatDate(item.published_at_utc)} · {item.event_category.replaceAll('_', ' ')} · relevance {item.asset_relevance ?? '—'}</small>
            </article>
          ))}</div> : <p className="muted">No timestamp-verified recent multi-source articles were collected for this asset.</p>}
        </div>
        <div className="news-subsection"><h3>News impact model</h3><ModelPredictionCard title="News price impact" model={predictions.models?.news} horizons={['15m', '1h', '4h', '24h']} /></div>
        {collection.excluded_old_or_undated_news_count > 0 && <p className="caution">{collection.excluded_old_or_undated_news_count} old or undated feed item(s) were excluded from recent-news display.</p>}
      </section>

      <section className="result-section">
        <div className="section-heading"><div><span className="eyebrow">05 / CATALYST CALENDAR</span><h2>Binance announcements & scheduled events</h2></div><StatusBadge status={predictions.models?.event?.status} /></div>
        <div className="two-column">
          <div className="news-subsection"><h3>Official Binance announcements</h3>
            {collection.announcements?.length ? <div className="news-list">{collection.announcements.map((item) => (
              <article className="news-item" key={item.article_id}><strong><a href={item.url} target="_blank" rel="noreferrer">{item.title}</a></strong><p>Category: {item.event_category.replaceAll('_', ' ')}</p><small>Publication timestamp not exposed by the page adapter · Retrieved {formatDate(item.retrieved_at_utc)}</small></article>
            ))}</div> : <p className="muted">No parseable official Binance announcement was collected.</p>}
            <ModelPredictionCard title="Announcement impact" model={predictions.models?.announcement} horizons={['15m', '1h', '4h', '24h']} />
          </div>
          <div className="news-subsection"><h3>Upcoming CoinMarketCal events</h3>
            {collection.scheduled_events?.length ? <div className="news-list">{collection.scheduled_events.map((item) => (
              <article className="news-item" key={item.article_id}><div className="news-item-heading"><strong><a href={item.url} target="_blank" rel="noreferrer">{item.title}</a></strong><Pill>{item.event_date_estimated ? 'Estimated' : 'Confirmed'}</Pill></div><p>{item.description || 'No event description supplied.'}</p><small>{item.event_date_display || formatDate(item.event_at_utc)} · category {item.event_category.replaceAll('_', ' ')} · publication time not provided</small></article>
            ))}</div> : <p className="muted">No scheduled events were returned for a configured, verified coin slug.</p>}
            <ModelPredictionCard title="Event volatility sensitivity" model={predictions.models?.event} horizons={['4h', '24h']} />
          </div>
        </div>
      </section>

      <section className="result-section">
        <div className="section-heading"><div><span className="eyebrow">06 / DELTA & ORDER FLOW</span><h2>Liquidity and derivatives</h2></div><StatusBadge status={orderflow.status} /></div>
        <p className="section-summary">{orderflow.source || 'Order-flow source unavailable'} · observed {formatDate(orderflow.observed_at_utc)}</p>
        <div className="overview-grid">
          <Metric label="Bar taker volume delta" value={orderflow.volume_delta?.available ? `${formatQuantity(orderflow.volume_delta.bar_volume_delta)} ${orderflow.volume_delta.unit}` : 'Unavailable'} note={orderflow.volume_delta?.source || 'No trade stream'} tone={Number(orderflow.volume_delta?.bar_volume_delta) >= 0 ? 'positive' : 'negative'} />
          <Metric label="CVD (current window)" value={orderflow.cvd?.available ? formatQuantity(orderflow.cvd.latest) : 'Unavailable'} note={orderflow.cvd?.source || 'No cumulative series'} />
          <Metric label="Order-book depth delta" value={orderflow.orderbook?.available ? `${formatUsdt(orderflow.orderbook.orderbook_depth_delta_usd)} USD` : 'Unavailable'} note={orderflow.orderbook?.source || 'No valid book snapshot'} />
          <Metric label="Order-book depth ratio" value={orderflow.orderbook?.available && orderflow.orderbook.orderbook_depth_ratio != null ? `${(orderflow.orderbook.orderbook_depth_ratio * 100).toFixed(2)}%` : 'Unavailable'} note="Resting liquidity, not executed buying/selling" />
          <Metric label="Open-interest change (5m)" value={orderflow.open_interest?.available ? formatQuantity(orderflow.open_interest.open_interest_delta) : 'Unavailable'} note={orderflow.open_interest?.source || 'No aligned history'} />
          <Metric label="Funding rate" value={orderflow.funding?.available ? `${(orderflow.funding.funding_rate * 100).toFixed(5)}%` : 'Unavailable'} note="Binance USD-M snapshot" />
          <Metric label="Global long/short accounts" value={orderflow.long_short_ratio?.available ? Number(orderflow.long_short_ratio.long_short_ratio).toFixed(3) : 'Unavailable'} note={orderflow.long_short_ratio?.source || 'No ratio'} />
          <Metric label="Long liquidations" value={orderflow.coinglass_analysis?.aggregated_liquidations?.long_usd != null ? `${formatUsdt(orderflow.coinglass_analysis.aggregated_liquidations.long_usd)} USD` : 'Unavailable'} note={orderflow.coinglass_analysis?.aggregated_liquidations?.source || 'CoinGlass plan/key not available'} />
        </div>
        <div className="two-column">
          <div className="news-subsection"><h3>Recent CVD series</h3><MiniSeries values={orderflow.cvd?.values} /><p className="muted">{orderflow.cvd_analysis?.available ? `Price/CVD: ${orderflow.cvd_analysis.divergence}` : 'Price/CVD divergence requires aligned historical price and flow bars.'}</p></div>
          <div className="news-subsection"><h3>CoinGlass aggregated signals</h3>
            <p>Taker delta: {orderflow.coinglass_analysis?.aggregated_futures_taker_delta_usd?.available ? `${formatUsdt(orderflow.coinglass_analysis.aggregated_futures_taker_delta_usd.value)} USD / 24h` : 'Unavailable'}</p>
            <p>Aggregated depth delta: {orderflow.coinglass_analysis?.aggregated_orderbook_depth?.available ? `${formatUsdt(orderflow.coinglass_analysis.aggregated_orderbook_depth.depth_delta_usd)} USD` : 'Unavailable'}</p>
            <p>Aggregated OI change: {orderflow.coinglass_analysis?.aggregated_open_interest_delta?.available ? formatUsdt(orderflow.coinglass_analysis.aggregated_open_interest_delta.value) : 'Unavailable'}</p>
            <p>Spot CVD / footprint: not returned by the configured endpoint set.</p>
            <p className="caution">Depth is cancellable resting liquidity. Binance values are single-exchange; CoinGlass values are separately labeled aggregates.</p>
          </div>
        </div>
        <ModelPredictionCard title="Order-flow prediction" model={predictions.models?.orderflow} horizons={['5m', '15m', '1h', '4h']} />
      </section>

      <section className="result-section">
        <div className="section-heading"><div><span className="eyebrow">07 / MODEL COVERAGE</span><h2>Independent prediction center</h2></div><StatusBadge status={predictions.ensemble?.status} /></div>
        <p className="section-summary">Only trained models with chronological validation contribute. Missing providers do not become neutral predictions.</p>
        <div className="prediction-model-grid">
          <ModelPredictionCard title="Technical ML" model={predictions.models?.technical} horizons={['15m', '1h', '4h']} />
          <ModelPredictionCard title="News ML" model={predictions.models?.news} horizons={['15m', '1h', '4h', '24h']} />
          <ModelPredictionCard title="Announcement ML" model={predictions.models?.announcement} horizons={['15m', '1h', '4h', '24h']} />
          <ModelPredictionCard title="Event sensitivity ML" model={predictions.models?.event} horizons={['4h', '24h']} />
          <ModelPredictionCard title="Order-flow ML" model={predictions.models?.orderflow} horizons={['5m', '15m', '1h', '4h']} />
          <ModelPredictionCard title="Coverage-aware ensemble" model={predictions.ensemble} horizons={['15m', '1h', '4h']} />
        </div>
      </section>

      <section className="result-section final-section">
        <div className="section-heading"><div><span className="eyebrow">04 / GROK FINAL DECISION</span><h2>Grok assessment</h2><small className="model-name">{decision.model || 'Configured Grok model'}</small></div><Pill tone={action.toLowerCase()}>{action}</Pill></div>
        <p className="section-summary">{decision.summary || 'No final assessment was returned.'}</p>
        {!decision.available && <div className="notice">{decision.summary || 'Grok was unavailable. No trade setup is provided.'}</div>}
        {decision.technical_summary && <p className="section-summary"><strong>Technical assessment:</strong> {decision.technical_summary}</p>}
        {decision.ml_summary && <p className="section-summary"><strong>ML assessment:</strong> {decision.ml_summary}</p>}
        <div className="two-column assessment-grid">
          <ListBlock title="News assessment" items={decision.news_assessment ? [decision.news_assessment] : []} />
          <ListBlock title="Announcement assessment" items={decision.announcement_assessment ? [decision.announcement_assessment] : []} />
          <ListBlock title="Scheduled-event assessment" items={decision.event_assessment ? [decision.event_assessment] : []} />
          <ListBlock title="Order-flow assessment" items={decision.orderflow_assessment ? [decision.orderflow_assessment] : []} />
          <ListBlock title="Delta / CVD assessment" items={decision.delta_assessment ? [decision.delta_assessment] : []} />
          <ListBlock title="Ensemble assessment" items={decision.ensemble_assessment ? [decision.ensemble_assessment] : []} />
        </div>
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
          <ListBlock title="Contradictory evidence" items={decision.contradictory_evidence} />
          <ListBlock title="Major risks" items={[...cleanList(decision.bearish_factors), ...cleanList(decision.risk_flags)]} />
        </div>
        {!!decision.news_sources?.length && <div className="news-subsection"><h3>Sources referenced in final assessment</h3><div className="news-list">{decision.news_sources.map((source) => <article className="news-item" key={source.url}><a href={source.url} target="_blank" rel="noreferrer">{source.title || source.url}</a><small>{source.url}</small></article>)}</div></div>}
        {decision.invalidation && <div className="invalidation"><strong>Invalidation conditions</strong><p>{decision.invalidation}</p></div>}
        <div className={`risk-validation ${result.risk_validation?.valid === false ? 'rejected' : result.risk_validation?.status === 'validated' ? 'validated' : ''}`}>
          <strong>Python risk validation · {result.risk_validation?.status || decision.risk_validation?.status || 'not reported'}</strong>
          <span>{result.risk_validation?.message || decision.risk_validation?.message || 'Risk validation result was not included.'}</span>
        </div>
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
      <section className="result-section usage-section">
        <div className="section-heading"><div><span className="eyebrow">REQUEST MONITORING</span><h2>Grok API usage</h2></div><Pill>{result.grok_usage?.request_count ?? 0} requests</Pill></div>
        <div className="usage-grid">
          <Metric label="Model" value={result.grok_usage?.model || '—'} />
          <Metric label="Input tokens" value={result.grok_usage?.input_tokens ?? 'Not reported'} />
          <Metric label="Output tokens" value={result.grok_usage?.output_tokens ?? 'Not reported'} />
          <Metric label="Total tokens" value={result.grok_usage?.total_tokens ?? 'Not reported'} />
          <Metric label="Request duration" value={result.grok_usage?.request_duration_ms != null ? `${result.grok_usage.request_duration_ms} ms` : 'Not reported'} />
          <Metric label="Provider-reported cost" value={result.grok_usage?.provider_reported_cost_usd != null ? `${result.grok_usage.provider_reported_cost_usd} USD` : 'Not reported'} note="No cost estimate is invented" />
        </div>
        <div className="usage-requests">{(result.grok_usage?.requests || []).map((usage, index) => <span key={`${usage.request_status}-${index}`}>{usage.request_type || (index === 0 ? 'News research' : 'Final decision')}: {usage.request_status} · {usage.model} · {usage.request_duration_ms ?? '—'} ms</span>)}</div>
      </section>
    </div>
  )
}

function App() {
  const [symbol, setSymbol] = useState('BTC')
  const [selectedSymbols, setSelectedSymbols] = useState(['BTC'])
  const [health, setHealth] = useState('checking')
  const [config, setConfig] = useState(null)
  const [results, setResults] = useState(null)
  const [analysisFailures, setAnalysisFailures] = useState([])
  const [ticker, setTicker] = useState(null)
  const [tickerError, setTickerError] = useState('')
  const [lastRun, setLastRun] = useState(null)
  const [historyRows, setHistoryRows] = useState([])
  const [historyMetrics, setHistoryMetrics] = useState([])
  const [historyError, setHistoryError] = useState('')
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

  const loadHistory = useCallback(async () => {
    try {
      const [rows, outcomes] = await Promise.all([
        request('/api/v1/history?limit=30'),
        request('/api/v1/predictions/outcomes?limit=500'),
      ])
      setHistoryRows(rows)
      setHistoryMetrics(outcomes.metrics || [])
      setHistoryError('')
    } catch (err) {
      setHistoryError(err.message || 'Analysis history could not be loaded.')
    }
  }, [])

  useEffect(() => {
    if (health === 'online') loadHistory()
  }, [health, loadHistory])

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
    let symbols
    try {
      normalized = normalizeSymbol(value)
      symbols = [...new Set([normalized, ...selectedSymbols.map(normalizeSymbol)])]
      if (symbols.length > 8) throw new Error('Analyze up to 8 assets at once.')
    }
    catch (err) { setError(err.message); return }
    setResults(null)
    setAnalysisFailures([])
    setLoading(true)
    try {
      const response = await request('/api/v1/analyze', {
        method: 'POST',
        body: JSON.stringify({
          symbols,
          timeframe: '15m',
          candle_limit: 500,
          news_lookback_hours: 24,
          news_max_items: 8,
        }),
      })
      const completed = (response.results || []).filter((item) => item.status === 'ok')
      if (!completed.length) throw new Error(response.failures?.map((item) => `${item.symbol}: ${item.error}`).join(' · ') || 'No analysis result was returned.')
      setResults(completed)
      setAnalysisFailures(response.failures || [])
      setLastRun(response.created_at_utc || completed[0].analyzed_at_utc)
      await loadHistory()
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

  const toggleSymbol = (value) => {
    setSelectedSymbols((current) => current.includes(value)
      ? current.filter((item) => item !== value)
      : current.length < 8 ? [...current, value] : current)
  }

  const openHistoryItem = async (item) => {
    try {
      const detail = await request(`/api/v1/history/${item.id}`)
      setResults([detail.payload])
      setAnalysisFailures([])
      setLastRun(detail.created_at_utc)
      window.scrollTo({ top: 0, behavior: 'smooth' })
    } catch (err) {
      setHistoryError(err.message || 'Saved analysis could not be opened.')
    }
  }

  const currentPair = normalizeSymbolOrEmpty(symbol)

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" onClick={(event) => { event.preventDefault(); setResults(null) }}>
          <span className="brand-mark">P</span><span><strong>Prime Edge Crypto</strong><small>Independent market research</small></span>
        </a>
        <div className="connection-status"><i className={`connection-dot ${health}`} />{health === 'online' ? 'API connected' : health === 'offline' ? 'Backend unavailable' : 'Connecting…'}</div>
      </header>

      <main className="page-content">
        <section className="hero">
          <span className="eyebrow">MARKET RESEARCH, SIMPLIFIED</span>
          <h1>Clarity for your next market decision.</h1>
          <p>Choose assets. Compare independent signals. Review a measured final assessment.</p>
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
          <div className="quick-picks"><span>Add assets · {selectedSymbols.length}/8</span>{QUICK_SYMBOLS.map((item) => <button className={selectedSymbols.includes(item) ? 'selected' : ''} type="button" key={item} onClick={() => toggleSymbol(item)} disabled={loading}>{selectedSymbols.includes(item) ? '✓ ' : ''}{item}</button>)}</div>
          <p className="selection-note">The entered symbol is always included. Selected assets are analyzed together (maximum 8).</p>
          <div className="provider-status">
            <span><i className="status-dot online" />Binance market data</span>
            <span><i className={`status-dot ${config?.grok?.configured ? 'online' : 'missing'}`} />Grok research + decision</span>
          </div>
        </section>

        {error && <div className="error-banner" role="alert"><span>{error}</span><button type="button" onClick={() => setError('')} aria-label="Dismiss error">×</button></div>}

        {loading && <section className="loading-panel" aria-live="polite"><span className="large-spinner" /><div><strong>Building your market analysis</strong><p>Fetching Binance data, then Grok researches news and evaluates the combined technical and ML evidence.</p></div></section>}

        {!loading && !results && <section className="welcome-panel"><div className="welcome-icon">✳</div><h2>Your market overview starts here.</h2><p>Enter a symbol to review live market conditions, independent technical and news analysis, and a risk-aware AI assessment.</p><span>Analysis-only · No trades are placed</span></section>}

        {!loading && results && <div className="analysis-content">
          <div className="analysis-heading"><div><span className="eyebrow">ANALYSIS REPORT · {results.length} ASSET{results.length === 1 ? '' : 'S'}</span><h2>{results.map((item) => item.symbol.replace('/USDT', '')).join(' · ')} <span>/ USDT</span></h2></div><div className="analysis-meta"><span>Last analysis</span><strong>{formatDate(lastRun)}</strong></div></div>
          {analysisFailures.length > 0 && <div className="notice">Some symbols could not be analyzed: {analysisFailures.map((item) => `${item.symbol} (${item.error})`).join(' · ')}</div>}
          {results.map((item) => <article className="asset-report" key={`${item.symbol}-${item.id || item.analyzed_at_utc}`}>
            <div className="asset-report-heading"><h3>{assetName(item.symbol)} <span>{item.symbol}</span></h3><span>{formatDate(item.analyzed_at_utc)}</span></div>
            <AnalysisResults result={item} />
          </article>)}
        </div>}

        <section className="history-section">
          <div className="section-heading"><div><span className="eyebrow">PERSISTED SQLITE RECORDS</span><h2>Analysis history & measured outcomes</h2></div><button type="button" className="secondary-button" onClick={loadHistory} disabled={health !== 'online'}>Refresh</button></div>
          <p className="section-summary">Historical decision records are preserved. Prediction accuracy appears only after outcomes mature against completed Binance candles; it is not trade win-rate.</p>
          {historyError && <p className="notice">{historyError}</p>}
          {historyMetrics.length > 0 && <div className="history-metrics">{historyMetrics.map((metric) => <div className="history-metric" key={`${metric.model}-${metric.horizon}`}><strong>{metric.model} · {metric.horizon}</strong><span>{metric.directional_accuracy == null ? 'Accuracy unavailable' : `${(metric.directional_accuracy * 100).toFixed(1)}% directional accuracy`}</span><small>{metric.matured_outcomes} matured outcomes · not win-rate</small></div>)}</div>}
          {historyRows.length ? <div className="history-table">{historyRows.map((item) => <div className="history-row" key={item.id}><span>{formatDate(item.created_at_utc)}</span><strong>{item.symbol}</strong><Pill tone={item.action?.toLowerCase()}>{item.action || 'WAIT'}</Pill><span>{item.latest_price == null ? '—' : `${formatPrice(item.latest_price)} USDT`}</span><button type="button" onClick={() => openHistoryItem(item)}>Open saved report</button></div>)}</div> : <p className="muted">No saved analyses are available yet.</p>}
        </section>

        <footer className="page-footer">
          <span><span className="footer-dot" />{config?.grok?.configured ? `Grok · ${config.grok.model}` : 'Grok · not configured'}</span>
          <span>© 2026 Prime Edge Crypto. All rights reserved.</span>
        </footer>
      </main>
    </div>
  )
}

export default App
