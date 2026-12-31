from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

logging.getLogger("httpx").setLevel(logging.WARNING)


@dataclass
class CollectorResult:
    source: str
    status: str
    articles: list[dict[str, Any]] = field(default_factory=list)
    message: str | None = None
    retrieved_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    http_status: int | None = None
    last_error: str | None = None
    context: dict[str, Any] = field(default_factory=dict)
    query_used: str | None = None
    articles_found: int | None = None


def failed_collector(source: str, exc: Exception, message: str) -> CollectorResult:
    http_status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        status = "timeout"
    elif isinstance(exc, httpx.NetworkError):
        status = "connection_error"
    elif isinstance(exc, httpx.HTTPStatusError) and http_status == 429:
        status = "rate_limited"
    elif isinstance(exc, httpx.HTTPStatusError) and http_status and http_status >= 500:
        status = "temporarily_unavailable"
    elif isinstance(exc, httpx.HTTPStatusError):
        status = "invalid_response"
    elif isinstance(exc, (ValueError, TypeError)):
        status = "invalid_response"
    else:
        status = "error"
    return CollectorResult(
        source=source,
        status=status,
        message=f"{message} ({type(exc).__name__}).",
        http_status=http_status,
        last_error=type(exc).__name__,
    )


async def fetch_text(url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: int = 20) -> str:
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=min(timeout, 10))) as client:
        async def request() -> str:
            for attempt in range(3):
                try:
                    response = await client.get(url, params=params, headers=headers)
                    response.raise_for_status()
                    return response.text
                except (httpx.TimeoutException, httpx.NetworkError):
                    if attempt == 2:
                        raise
                    await asyncio.sleep(0.25 * (2 ** attempt))
                except httpx.HTTPStatusError as exc:
                    if (exc.response.status_code != 429 and exc.response.status_code < 500) or attempt == 2:
                        raise
                    await asyncio.sleep(0.25 * (2 ** attempt))
            raise RuntimeError("HTTP request retry loop ended unexpectedly.")

        return await asyncio.wait_for(request(), timeout=max(0.05, timeout))


async def fetch_json(url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: int = 20) -> dict[str, Any] | list[Any]:
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=min(timeout, 10))) as client:
        async def request() -> dict[str, Any] | list[Any]:
            for attempt in range(3):
                try:
                    response = await client.get(url, params=params, headers=headers)
                    response.raise_for_status()
                    body = response.json()
                    if not isinstance(body, (dict, list)):
                        raise ValueError("Provider returned an unsupported JSON shape.")
                    return body
                except (httpx.TimeoutException, httpx.NetworkError):
                    if attempt == 2:
                        raise
                    await asyncio.sleep(0.25 * (2 ** attempt))
                except httpx.HTTPStatusError as exc:
                    if (exc.response.status_code != 429 and exc.response.status_code < 500) or attempt == 2:
                        raise
                    await asyncio.sleep(0.25 * (2 ** attempt))
            raise RuntimeError("HTTP request retry loop ended unexpectedly.")

        return await asyncio.wait_for(request(), timeout=max(0.05, timeout))
