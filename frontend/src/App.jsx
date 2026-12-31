import { useEffect, useState } from 'react'

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '')
const QUICK_SYMBOLS = ['BTC', 'ETH', 'SOL', 'XRP', 'BNB']
const DIRECTIONS = [
  { key: 'up', label: 'Bullish', tone: 'up' },
  { key: 'neutral', label: 'Neutral', tone: 'neutral' },
  { key: 'down', label: 'Bearish', tone: 'down' },
]

async function request(path) {
  const response = await fetch(`${API_BASE_URL}${path}`)
  const contentType = response.headers.get('content-type') || ''
  const body = contentType.includes('application/json') ? await response.json() : await response.text()
  if (!response.ok) {
    const message = typeof body === 'object' ? (body.detail || JSON.stringify(body)) : body
    throw new Error(message || `Request failed (${response.status})`)
  }
  return body
}

function normalizeSymbol(value) {
  const symbol = value.trim().toUpperCase().replace(/\s/g, '')
  const normalized = symbol.endsWith('/USDT')
    ? symbol
    : symbol.endsWith('USDT')
      ? `${symbol.slice(0, -4)}/USDT`
      : `${symbol}/USDT`
  if (!/^[A-Z0-9]{2,20}\/USDT$/.test(normalized)) {
    throw new Error('Enter a crypto symbol such as BTC, ETH, or SOL.')
  }
  return normalized
}

function marketImpactPath(symbol) {
  const asset = symbol.split('/')[0]
  return `/api/v1/market-impact/${encodeURIComponent(asset)}?lookback_hours=168&limit=40`
}

function formatTime(value) {
  if (!value) return ''
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleString()
}

function unavailablePredictionMessage(prediction) {
  const message = prediction?.message || ''
  const sampleProgress = message.match(/Need at least (\d+) matured.*have (\d+)/i)
  if (sampleProgress) {
    const required = Number(sampleProgress[1])
    const collected = Number(sampleProgress[2])
    return `Collecting history: ${collected}/${required} matured outcomes · ${Math.max(0, required - collected)} more needed before a validated overall percentage is available.`
  }
  return message || 'Not enough validated historical data yet. A percentage is unavailable.'
}

function DirectionProbabilities({ title, prediction, loading }) {
  const probabilities = prediction?.probabilities
  const available = prediction?.available
    && probabilities
    && DIRECTIONS.some(({ key }) => Number.isFinite(Number(probabilities[key])))

  return (
    <article className="probability-card">
      <div className="probability-card-heading">
        <h2>{title}</h2>
        <span>Next 15 min</span>
      </div>
      {available ? (
        <div className="direction-list">
          {DIRECTIONS.map(({ key, label, tone }) => {
            const percentage = Number(probabilities[key]) * 100
            return (
              <div className={`direction-row ${tone}`} key={key}>
                <span>{label}</span>
                <div className="direction-track">
                  <i style={{ width: `${Math.min(100, Math.max(0, percentage))}%` }} />
                </div>
                <strong>{percentage.toFixed(1)}%</strong>
              </div>
            )
          })}
        </div>
      ) : (
        <p className="model-unavailable" role="status">
          {loading
            ? 'Analyzing…'
            : unavailablePredictionMessage(prediction)}
        </p>
      )}
      {available && prediction.calibration_status && (
        <small className="calibration-note">
          Calibrated direction estimate · {prediction.historical_samples ?? 0} labeled samples
        </small>
      )}
    </article>
  )
}

function NewsHighlights({ title, articles, tone }) {
  return (
    <section className={`news-highlight ${tone}`}>
      <h3>{title}</h3>
      {articles.length ? (
        <ul>
          {articles.map((article) => (
            <li key={article.article_id}>
              <a href={article.original_url || article.url} target="_blank" rel="noreferrer">{article.headline || article.title}</a>
              <small>{article.source} · {formatTime(article.published_at_utc)}</small>
            </li>
          ))}
        </ul>
      ) : (
        <p>No matching {title.toLowerCase()} headlines in this scan.</p>
      )}
    </section>
  )
}

function ImpactProbabilities({ prediction }) {
  const probabilities = prediction?.probabilities
  if (!prediction?.available || !probabilities) {
    return <span className="impact-prediction-unavailable">Unavailable</span>
  }
  return (
    <div className="impact-probabilities">
      {[
        ['up', 'Bullish', 'positive'],
        ['down', 'Bearish', 'negative'],
        ['neutral', 'Neutral', 'neutral'],
      ].map(([key, label, tone]) => (
        <span className={tone} key={key}>
          {label} {Number(probabilities[key] * 100).toFixed(1)}%
        </span>
      ))}
    </div>
  )
}

function ImpactCard({ article }) {
  const predictions = article.impact_prediction || {}
  const availablePredictions = Object.entries(predictions)
    .filter(([, prediction]) => prediction.available)
  const pendingPrediction = Object.values(predictions).find((prediction) => !prediction.available)
  const label = article.sentiment === 'positive'
    ? 'Positive tone'
    : article.sentiment === 'negative'
      ? 'Negative tone'
      : article.sentiment === 'neutral' ? 'Neutral tone' : 'Tone unknown'
  return (
    <article className={`impact-card ${article.sentiment}`}>
      <div className="impact-card-topline">
        <span className="impact-asset">{article.symbol}</span>
        <span className={`impact-tone ${article.sentiment}`}>{label}</span>
      </div>
      <h3><a href={article.original_url} target="_blank" rel="noreferrer">{article.headline}</a></h3>
      <p className="impact-description">{article.description || 'No description supplied by the source.'}</p>
      <div className="impact-metadata">
        <span>{article.source}</span>
        <span>{article.category.replaceAll('_', ' ')}</span>
        <span>Impact: {article.impact}</span>
        <span>Relevance: {article.asset_relevance == null ? 'unknown' : `${(article.asset_relevance * 100).toFixed(0)}%`}</span>
        <span>Freshness: {article.freshness.replaceAll('_', ' ')}</span>
        <span>Published: {formatTime(article.published_at_utc) || 'time not provided'}</span>
        <span>Retrieved: {formatTime(article.retrieved_at_utc)}</span>
      </div>
      <div className="impact-model-block">
        <strong>ML directional impact</strong>
        {availablePredictions.length ? availablePredictions.map(([horizon, prediction]) => (
          <div className="impact-horizon" key={horizon}>
            <span>{horizon}</span>
            <ImpactProbabilities prediction={prediction} />
          </div>
        )) : (
          <p>
            {pendingPrediction?.message
              ? unavailablePredictionMessage(pendingPrediction)
              : 'Price-impact probabilities are unavailable until this item can be matched to validated model features.'}
          </p>
        )}
        {availablePredictions.length > 0 && (
          <small>
            {article.confidence_status.replaceAll('_', ' ')} · {availablePredictions[0][1].historical_samples} historical outcomes
          </small>
        )}
      </div>
      <p className="impact-explanation">{article.explanation}</p>
      <a className="impact-source-link" href={article.original_url} target="_blank" rel="noreferrer">Open original source ↗</a>
    </article>
  )
}

function MarketImpactSection({ report, onRefresh, refreshing, error }) {
  const [sentimentFilter, setSentimentFilter] = useState('all')
  const [highImpactOnly, setHighImpactOnly] = useState(false)
  const [sourceFilter, setSourceFilter] = useState('all')
  const [categoryFilter, setCategoryFilter] = useState('all')
  const [timeFilter, setTimeFilter] = useState('72')
  const summary = report.summary || {}
  const articles = report.articles || []
  const sourceStatuses = (report.source_status || []).filter((source) => source.source !== 'cryptopanic')
  const sources = [...new Map(articles.map((article) => [article.source_id, article.source])).entries()]
  const categories = [...new Set(articles.map((article) => article.category).filter(Boolean))]
  const cutoff = Date.now() - Number(timeFilter) * 60 * 60 * 1000
  const filtered = articles.filter((article) => {
    if (sentimentFilter !== 'all' && article.sentiment !== sentimentFilter) return false
    if (highImpactOnly && article.impact !== 'high') return false
    if (sourceFilter !== 'all' && article.source_id !== sourceFilter) return false
    if (categoryFilter !== 'all' && article.category !== categoryFilter) return false
    if (timeFilter !== 'all') {
      const published = Date.parse(article.published_at_utc || '')
      if (!Number.isFinite(published) || published < cutoff) return false
    }
    return true
  }).sort((left, right) => (
    Number(right.asset_relevance || 0) - Number(left.asset_relevance || 0)
    || String(right.published_at_utc || '').localeCompare(String(left.published_at_utc || ''))
  ))

  return (
    <section className="market-impact-section" aria-live="polite">
      <div className="market-impact-heading">
        <div>
          <span className="simple-kicker">NEWS · EVENTS · PRICE IMPACT</span>
          <h2>Market Impact Intelligence</h2>
          <p>Real-time news, market events and their estimated impact on cryptocurrency prices.</p>
        </div>
        <button type="button" className="impact-refresh" onClick={onRefresh} disabled={refreshing}>
          {refreshing ? 'Refreshing…' : 'Refresh'}
        </button>
      </div>
      <div className="impact-updated">
        <span>Asset {report.symbol}</span>
        <span>Updated {formatTime(report.retrieved_at_utc)}</span>
        <span>Auto-refresh every {report.refresh_interval_seconds || 300}s</span>
        <span>Scan: {String(report.scan_status || report.status).replaceAll('_', ' ').toLowerCase()}</span>
      </div>
      {error && <p className="simple-error" role="alert">{error}</p>}
      {!!report.data_warnings?.length && <p className="impact-warning">{report.data_warnings.join(' ')}</p>}

      <div className="impact-summary-grid">
        <div><span>Relevant articles</span><strong>{summary.total_relevant_articles ?? articles.length}</strong></div>
        <div className="positive"><span>Positive tone</span><strong>{summary.positive ?? 0}</strong></div>
        <div className="negative"><span>Negative tone</span><strong>{summary.negative ?? 0}</strong></div>
        <div className="neutral"><span>Neutral tone</span><strong>{summary.neutral ?? 0}</strong></div>
        <div><span>High impact</span><strong>{summary.high_impact_events ?? 0}</strong></div>
        <div><span>Duplicates removed</span><strong>{summary.deduplicated_articles ?? 0}</strong></div>
      </div>
      <p className="impact-summary-note">
        Headline tone: {Object.entries(summary.sentiment_percentages || {})
          .map(([tone, value]) => `${tone} ${Number(value).toFixed(0)}%`).join(' · ') || 'not enough classifiable headlines'}.
        {' '}These are sentiment shares, not probabilities of price movement.
        {' '}Overall ML: {report.overall_prediction?.status?.replaceAll('_', ' ') || 'unavailable'}.
        {' '}Technical ML: {report.technical_prediction?.status?.replaceAll('_', ' ') || 'unavailable'}.
        {' '}Order-flow ML: {report.orderflow?.ml_prediction?.status?.replaceAll('_', ' ') || 'unavailable'}.
      </p>

      <div className="impact-source-status">
        <strong>Source status</strong>
        <div>
          {sourceStatuses.map((source) => (
            <span className={`source-chip ${String(source.status).startsWith('SUCCESS') ? 'ok' : 'warning'}`} key={source.source}>
              {source.source_name || source.source}: {String(source.status || 'unknown').replaceAll('_', ' ').toLowerCase()}
            </span>
          ))}
        </div>
      </div>

      <div className="impact-filters" aria-label="Market impact filters">
        <label>Sentiment
          <select value={sentimentFilter} onChange={(event) => setSentimentFilter(event.target.value)}>
            <option value="all">All</option><option value="positive">Positive</option>
            <option value="negative">Negative</option><option value="neutral">Neutral</option>
          </select>
        </label>
        <label>Source
          <select value={sourceFilter} onChange={(event) => setSourceFilter(event.target.value)}>
            <option value="all">All sources</option>
            {sources.map(([id, name]) => <option value={id} key={id}>{name}</option>)}
          </select>
        </label>
        <label>Category
          <select value={categoryFilter} onChange={(event) => setCategoryFilter(event.target.value)}>
            <option value="all">All categories</option>
            {categories.map((category) => <option value={category} key={category}>{category.replaceAll('_', ' ')}</option>)}
          </select>
        </label>
        <label>Publication time
          <select value={timeFilter} onChange={(event) => setTimeFilter(event.target.value)}>
            <option value="1">Last 1 hour</option><option value="6">Last 6 hours</option>
            <option value="24">Last 24 hours</option><option value="72">Last 72 hours</option>
            <option value="168">Last 7 days</option><option value="all">Any known date</option>
          </select>
        </label>
        <label className="high-impact-filter">
          <input type="checkbox" checked={highImpactOnly} onChange={(event) => setHighImpactOnly(event.target.checked)} />
          High-impact only
        </label>
      </div>
      <div className="impact-cards-heading">
        <h3>Market-moving information</h3><span>{filtered.length} shown</span>
      </div>
      {filtered.length ? (
        <div className="impact-card-grid">
          {filtered.map((article) => <ImpactCard article={article} key={article.article_id} />)}
        </div>
      ) : (
        <p className="impact-empty">No articles match these filters. Check source status and publication-time availability.</p>
      )}
    </section>
  )
}

function App() {
  const [symbol, setSymbol] = useState('')
  const [health, setHealth] = useState('checking')
  const [report, setReport] = useState(null)
  const [analyzedSymbol, setAnalyzedSymbol] = useState('')
  const [loading, setLoading] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState('')
  const [impactError, setImpactError] = useState('')

  useEffect(() => {
    let active = true
    request('/health')
      .then((response) => {
        if (active) setHealth(response.status === 'ok' ? 'online' : 'offline')
      })
      .catch(() => {
        if (active) setHealth('offline')
      })
    return () => { active = false }
  }, [])

  const analyze = async (value = symbol) => {
    let normalized
    try {
      normalized = normalizeSymbol(value)
    } catch (requestError) {
      setError(requestError.message)
      return
    }

    setSymbol(normalized.replace('/USDT', ''))
    setAnalyzedSymbol(normalized)
    setReport(null)
    setError('')
    setImpactError('')
    setLoading(true)
    try {
      const result = await request(marketImpactPath(normalized))
      setReport(result)
    } catch (requestError) {
      setError(requestError.message || 'Analysis failed. Check the backend connection and try again.')
    } finally {
      setLoading(false)
    }
  }

  const refreshImpact = async () => {
    if (!analyzedSymbol || refreshing) return
    setRefreshing(true)
    setImpactError('')
    try {
      setReport(await request(marketImpactPath(analyzedSymbol)))
    } catch (requestError) {
      setImpactError(requestError.message || 'Market impact refresh failed.')
    } finally {
      setRefreshing(false)
    }
  }

  useEffect(() => {
    if (!report || !analyzedSymbol) return undefined
    const intervalSeconds = Math.max(30, Number(report.refresh_interval_seconds) || 300)
    const timer = window.setInterval(async () => {
      try {
        setReport(await request(marketImpactPath(analyzedSymbol)))
        setImpactError('')
      } catch (requestError) {
        setImpactError(requestError.message || 'Automatic market impact refresh failed.')
      }
    }, intervalSeconds * 1000)
    return () => window.clearInterval(timer)
  }, [analyzedSymbol, report?.refresh_interval_seconds])

  const submit = (event) => {
    event.preventDefault()
    if (!loading) analyze()
  }

  const technical = report?.technical_prediction?.predictions?.['15m']
  const news = report?.overall_prediction?.predictions?.['15m']
  const articles = report?.articles || []
  const classifiableArticles = articles.filter((article) =>
    ['positive', 'negative', 'neutral'].includes(article.sentiment),
  )
  const toneCounts = classifiableArticles.reduce((counts, article) => {
    counts[article.sentiment] += 1
    return counts
  }, { positive: 0, negative: 0, neutral: 0 })
  const tonePercent = (count) => classifiableArticles.length
    ? `${((count / classifiableArticles.length) * 100).toFixed(0)}%`
    : '—'
  const recentByTone = (tone) => articles
    .filter((article) => article.sentiment === tone)
    .sort((left, right) => (
      Number(right.asset_relevance || 0) - Number(left.asset_relevance || 0)
      || String(right.published_at_utc || '').localeCompare(String(left.published_at_utc || ''))
    ))
    .slice(0, 3)

  return (
    <div className="simple-app">
      <header className="simple-header">
        <a className="simple-brand" href="/" aria-label="Prime Edge Crypto home">
          <span className="simple-brand-mark" aria-hidden="true">P</span>
          <span className="simple-brand-copy">
            <strong>Prime Edge Crypto</strong>
            <small>Independent market research</small>
          </span>
        </a>
        <span className={`simple-connection ${health}`}>
          <i />{health === 'online' ? 'Connected' : health === 'offline' ? 'Backend unavailable' : 'Connecting'}
        </span>
      </header>

      <main className="simple-main">
        <span className="simple-kicker">CRYPTO DIRECTION ANALYSIS</span>
        <h1>Enter a cryptocurrency</h1>
        <p className="simple-intro">Get concise technical and news-based ML direction estimates.</p>

        <form className="simple-search" onSubmit={submit}>
          <input
            aria-label="Cryptocurrency symbol"
            autoComplete="off"
            placeholder="BTC, ETH, SOL…"
            value={symbol}
            onChange={(event) => {
              setSymbol(event.target.value)
              setReport(null)
              setError('')
              setImpactError('')
            }}
            disabled={loading}
          />
          <span>/ USDT</span>
          <button type="submit" disabled={loading || health !== 'online'}>
            {loading ? 'Analyzing…' : 'Analyze'}
          </button>
        </form>

        <div className="simple-quick-picks" aria-label="Popular cryptocurrencies">
          {QUICK_SYMBOLS.map((coin) => (
            <button type="button" key={coin} disabled={loading} onClick={() => analyze(coin)}>
              {coin}
            </button>
          ))}
        </div>

        {error && <p className="simple-error" role="alert">{error}</p>}

        {loading && <div className="simple-loading" role="status">Collecting public news and calculating ML estimates…</div>}

        {report && !loading && (
          <section className="simple-results" aria-live="polite">
            <div className="simple-result-heading">
              <div>
                <span>ANALYSIS</span>
                <h2>{analyzedSymbol}</h2>
              </div>
              <small>{formatTime(report.retrieved_at_utc)}</small>
            </div>

            {report.ml_error && <p className="simple-error" role="alert">{report.ml_error}</p>}

            <div className="probability-grid">
              <DirectionProbabilities title="Overall ML · Technical + News" prediction={news} loading={false} />
              <DirectionProbabilities title="Technical ML" prediction={technical} loading={false} />
            </div>

            <p className="simple-disclaimer">
              Bullish/bearish percentages estimate 15-minute price direction, not profit. The overall model uses technical and news features and stays unavailable until enough historical outcomes validate it.
            </p>

            <div className="simple-news">
              <div className="simple-news-heading">
                <div>
                  <h2>News headline tone</h2>
                  <small>{report.sentiment_model?.model || 'Local text classifier'} · not a price probability</small>
                </div>
                <span>{classifiableArticles.length} classified</span>
              </div>
              {classifiableArticles.length
                ? <p className="sentiment-percentages">
                  Positive <strong>{tonePercent(toneCounts.positive)}</strong>
                  <span>·</span> Neutral <strong>{tonePercent(toneCounts.neutral)}</strong>
                  <span>·</span> Negative <strong>{tonePercent(toneCounts.negative)}</strong>
                  <small>Share of classified, coin-matched headlines</small>
                </p>
                : <p className="model-unavailable">No classifiable matching headlines were found in this scan.</p>}
              <div className="news-highlight-grid">
                <NewsHighlights title="Positive headlines" tone="positive" articles={recentByTone('positive')} />
                <NewsHighlights title="Negative headlines" tone="negative" articles={recentByTone('negative')} />
              </div>
            </div>
          </section>
        )}

        {report && !loading && (
          <MarketImpactSection
            report={report}
            onRefresh={refreshImpact}
            refreshing={refreshing}
            error={impactError}
          />
        )}

        {!report && !loading && !error && (
          <p className="simple-empty">Enter a coin symbol to start. Example: BTC</p>
        )}
      </main>
      <footer className="simple-footer">© 2027 Prime Edge Crypto. All rights reserved.</footer>
    </div>
  )
}

export default App
