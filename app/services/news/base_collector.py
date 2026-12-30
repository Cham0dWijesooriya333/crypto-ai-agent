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


async def fetch_text(url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: int = 20) -> str:
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=min(timeout, 10))) as client:
        for attempt in range(3):
            try:
                response = await client.get(url, params=params, headers=headers)
                if response.status_code == 429 or response.status_code >= 500:
                    response.raise_for_status()
                response.raise_for_status()
                return response.text
            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt == 2:
                    raise
                await asyncio.sleep(0.25 * (2 ** attempt))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 429 and exc.response.status_code < 500 or attempt == 2:
                    raise
                await asyncio.sleep(0.25 * (2 ** attempt))
    raise RuntimeError("HTTP request retry loop ended unexpectedly.")


async def fetch_json(url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: int = 20) -> dict[str, Any] | list[Any]:
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=min(timeout, 10))) as client:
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
                if exc.response.status_code != 429 and exc.response.status_code < 500 or attempt == 2:
                    raise
                await asyncio.sleep(0.25 * (2 ** attempt))
    raise RuntimeError("HTTP request retry loop ended unexpectedly.")
