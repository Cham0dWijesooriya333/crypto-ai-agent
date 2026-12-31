from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import urljoin

from app.config import settings
from app.services.news.base_collector import CollectorResult, failed_collector, fetch_text
from app.services.news.news_normalizer import normalize_article

ANNOUNCEMENTS_URL = "https://www.binance.com/en/support/announcement"


class _AnnouncementLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._href: str | None = None
        self._parts: list[str] = []
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        attributes = dict(attrs)
        href = attributes.get("href")
        if isinstance(href, str) and "/support/announcement/" in href:
            self._href = urljoin("https://www.binance.com", href)
            self._parts = []

    def handle_data(self, data: str) -> None:
        if self._href:
            self._parts.append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href:
            title = " ".join(part for part in self._parts if part)
            if title:
                self.links.append((title, self._href))
            self._href = None
            self._parts = []


async def collect_binance_announcements() -> CollectorResult:
    try:
        html = await fetch_text(
            ANNOUNCEMENTS_URL, headers={"User-Agent": "PrimeEdgeCrypto/1.0"},
            timeout=settings.news_provider_timeout_seconds,
        )
        parser = _AnnouncementLinkParser()
        parser.feed(html)
        rows = []
        for title, url in parser.links:
            item = normalize_article({
                "title": title, "url": url,
                "metadata": {"publication_timestamp_available": False},
            }, source_id="binance_announcements", source="Binance Official Announcements")
            if item:
                rows.append(item.model_dump())
        return CollectorResult(
            "binance_announcements",
            "ok" if rows else "invalid_response",
            rows,
            None if rows else "The public announcement page did not expose parseable article links.",
            http_status=200,
            articles_found=len(parser.links),
        )
    except Exception as exc:
        return failed_collector("binance_announcements", exc, "Binance public announcement page could not be read")
