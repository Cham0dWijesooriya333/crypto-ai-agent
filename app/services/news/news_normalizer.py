from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field


class NewsArticle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    article_id: str
    source_id: str
    source: str
    title: str = Field(max_length=400)
    description: str = Field(default="", max_length=4000)
    url: str = Field(max_length=2048)
    published_at_utc: str | None = None
    retrieved_at_utc: str
    currencies: list[str] = Field(default_factory=list)
    related_symbols: list[str] = Field(default_factory=list)
    event_at_utc: str | None = None
    event_date_display: str | None = None
    event_date_estimated: bool | None = None
    sentiment: str = "unknown"
    sentiment_method: str = "unavailable"
    sentiment_score: float | None = None
    sentiment_distribution: dict[str, float] = Field(default_factory=dict)
    sentiment_probabilities: dict[str, float] = Field(default_factory=dict)
    event_category: str = "other"
    asset_relevance: float | None = None
    relevance_score: float | None = None
    relevance_scope: str = "asset_specific"
    freshness: str = "unknown"
    impact: str = "unknown"
    novelty: str = "unscored"
    urgency: str = "unscored"
    source_quality: str = "unrated"
    provider_metadata: dict[str, Any] = Field(default_factory=dict)


def parse_timestamp(value: Any) -> str | None:
    if value is None or value == "":
        return None
    parsed: datetime | None = None
    if isinstance(value, (int, float)):
        parsed = datetime.fromtimestamp(value / 1000 if value > 10_000_000_000 else value, timezone.utc)
    elif isinstance(value, str):
        candidate = value.strip()
        for fmt in ("%Y%m%dT%H%M%SZ", "%Y%m%d%H%M%S"):
            try:
                parsed = datetime.strptime(candidate, fmt).replace(tzinfo=timezone.utc)
                break
            except ValueError:
                continue
        if parsed is None:
            try:
                parsed = datetime.fromisoformat(candidate.replace("Z", "+00:00"))
            except ValueError:
                try:
                    parsed = parsedate_to_datetime(candidate)
                except (TypeError, ValueError, OverflowError):
                    return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def canonical_url(value: str) -> str:
    try:
        parts = urlsplit(value.strip())
    except ValueError:
        return ""
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        return ""
    query = [(key, val) for key, val in parse_qsl(parts.query, keep_blank_values=True)
             if not key.lower().startswith(("utm_", "fbclid", "gclid"))]
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), urlencode(query), ""))


def clean_text(value: Any, limit: int = 4000) -> str:
    text = unescape(re.sub(r"<[^>]*>", " ", str(value or "")))
    return " ".join(text.split())[:limit]


def normalize_article(
    raw: dict[str, Any], *, source_id: str, source: str,
    default_url: str = "", retrieved_at_utc: str | None = None,
) -> NewsArticle | None:
    title = clean_text(raw.get("title") or raw.get("headline"), 400)
    url = canonical_url(str(raw.get("url") or raw.get("link") or default_url))
    if not title or not url:
        return None
    retrieved = retrieved_at_utc or datetime.now(timezone.utc).isoformat()
    published = parse_timestamp(raw.get("published_at_utc") or raw.get("published_at")
                                or raw.get("published") or raw.get("date") or raw.get("seendate"))
    currency_values = raw.get("currencies") or raw.get("coins") or []
    currencies: list[str] = []
    if isinstance(currency_values, str):
        currencies = [part.strip().upper() for part in currency_values.split(",") if part.strip()]
    elif isinstance(currency_values, list):
        for item in currency_values:
            value = item if isinstance(item, str) else item.get("code") or item.get("symbol") if isinstance(item, dict) else None
            if value:
                currencies.append(str(value).upper())
    identity = f"{url}\n{re.sub(r'[^a-z0-9]+', ' ', title.lower()).strip()}"
    article_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return NewsArticle(
        article_id=article_id,
        source_id=source_id,
        source=source,
        title=title,
        description=clean_text(raw.get("description") or raw.get("summary") or raw.get("body")),
        url=url,
        published_at_utc=published,
        retrieved_at_utc=retrieved,
        currencies=sorted(set(currencies)),
        event_at_utc=parse_timestamp(raw.get("event_at_utc") or raw.get("event_at")),
        event_date_display=clean_text(raw.get("displayedDate") or raw.get("event_date_display"), 160) or None,
        event_date_estimated=raw.get("isEstimated") if isinstance(raw.get("isEstimated"), bool) else None,
        provider_metadata=raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {},
    )
