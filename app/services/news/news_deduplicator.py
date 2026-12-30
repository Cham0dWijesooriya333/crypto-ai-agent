from __future__ import annotations

import re
from difflib import SequenceMatcher

from app.services.news.news_normalizer import NewsArticle


def _title_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def deduplicate_articles(articles: list[NewsArticle], threshold: float = 0.92) -> list[NewsArticle]:
    kept: list[NewsArticle] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    for article in sorted(
        articles,
        key=lambda item: (item.published_at_utc or item.retrieved_at_utc, item.source_id),
        reverse=True,
    ):
        if article.article_id in seen_ids or article.url in seen_urls:
            continue
        title = _title_key(article.title)
        if any(SequenceMatcher(None, title, _title_key(existing.title)).ratio() >= threshold for existing in kept):
            continue
        kept.append(article)
        seen_ids.add(article.article_id)
        seen_urls.add(article.url)
    return kept
