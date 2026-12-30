from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx

XAI_RESPONSES_URL = "https://api.x.ai/v1/responses"


class GrokAPIError(RuntimeError):
    def __init__(self, message: str, usage_monitor: dict[str, Any]):
        super().__init__(message)
        self.usage_monitor = usage_monitor


def output_text_from_response(body: dict[str, Any]) -> str:
    direct = body.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    chunks: list[str] = []
    for item in body.get("output", []) or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for content in item.get("content", []) or []:
            if isinstance(content, dict) and content.get("type") in {"output_text", "text"}:
                text = content.get("text")
                if isinstance(text, str):
                    chunks.append(text)
    if not chunks:
        raise ValueError("The Grok response did not contain readable output text.")
    return "\n".join(chunks).strip()


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Grok response was not valid JSON.")
    value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Grok response JSON must be an object.")
    return value


def extract_citations(body: dict[str, Any]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    for item in body.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []) or []:
            if not isinstance(content, dict):
                continue
            for annotation in content.get("annotations", []) or []:
                if isinstance(annotation, dict):
                    _append_source(found, annotation)
        candidates = list(item.get("sources", []) or [])
        action = item.get("action")
        if isinstance(action, dict):
            candidates.extend(action.get("sources", []) or [])
        for source in candidates:
            if isinstance(source, dict):
                _append_source(found, source)
    unique = {source["url"]: source for source in found}
    return list(unique.values())[:30]


def _append_source(found: list[dict[str, str]], source: dict[str, Any]) -> None:
    url = source.get("url") or source.get("uri")
    if isinstance(url, str) and url.startswith(("https://", "http://")):
        title = source.get("title") or source.get("text") or url
        found.append({"title": str(title)[:240], "url": url})


def _token_count(usage: dict[str, Any], *names: str) -> int | None:
    for name in names:
        value = usage.get(name)
        if isinstance(value, (int, float)) and value >= 0:
            return int(value)
    return None


def _monitor(
    *, model: str, usage: dict[str, Any] | None = None,
    duration_ms: float = 0, status: str, attempts: int = 0,
) -> dict[str, Any]:
    usage = usage if isinstance(usage, dict) else {}
    input_tokens = _token_count(usage, "input_tokens", "prompt_tokens")
    output_tokens = _token_count(usage, "output_tokens", "completion_tokens")
    total_tokens = _token_count(usage, "total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    reported_cost = usage.get("cost")
    if not isinstance(reported_cost, (int, float)):
        reported_cost = usage.get("cost_usd")
    if not isinstance(reported_cost, (int, float)):
        nano_usd = usage.get("cost_in_nano_usd")
        reported_cost = nano_usd / 1_000_000_000 if isinstance(nano_usd, (int, float)) else None
    if not isinstance(reported_cost, (int, float)):
        usd_ticks = usage.get("cost_in_usd_ticks")
        reported_cost = usd_ticks / 10_000_000_000 if isinstance(usd_ticks, (int, float)) else None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "model": model,
        "request_duration_ms": round(duration_ms, 2),
        "request_status": status,
        "attempts": attempts,
        "provider_reported_cost_usd": float(reported_cost) if reported_cost is not None else None,
    }


async def create_response(
    *, api_key: str, model: str, payload: dict[str, Any],
    timeout: int, retries: int = 2,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    request_payload = {"model": model, **payload}
    started = time.perf_counter()
    attempts = 0
    max_retries = max(0, retries)
    request_timeout = httpx.Timeout(timeout, connect=min(20.0, float(timeout)))

    async with httpx.AsyncClient(timeout=request_timeout) as client:
        while True:
            attempts += 1
            try:
                response = await client.post(XAI_RESPONSES_URL, headers=headers, json=request_payload)
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000
                if attempts <= max_retries:
                    await asyncio.sleep(0.25 * (2 ** (attempts - 1)))
                    continue
                monitor = _monitor(
                    model=model, duration_ms=elapsed_ms, status="network_error", attempts=attempts
                )
                if isinstance(exc, httpx.TimeoutException):
                    message = "Grok request timed out after retry attempts."
                else:
                    message = "Grok network request failed after retry attempts."
                raise GrokAPIError(message, monitor) from exc

            elapsed_ms = (time.perf_counter() - started) * 1000
            if response.status_code == 429 or response.status_code >= 500:
                if attempts <= max_retries:
                    await asyncio.sleep(0.25 * (2 ** (attempts - 1)))
                    continue
            if response.is_error:
                status_code = response.status_code
                monitor = _monitor(
                    model=model, duration_ms=elapsed_ms,
                    status=f"http_{status_code}", attempts=attempts,
                )
                if status_code == 401 or status_code == 403:
                    message = f"Grok authentication or permission error (HTTP {status_code}). Check XAI_API_KEY and model access."
                elif status_code == 429:
                    message = "Grok rate limit reached (HTTP 429); retry later."
                elif status_code >= 500:
                    message = f"Grok service error (HTTP {status_code}) after retry attempts."
                else:
                    message = f"Grok request was rejected (HTTP {status_code})."
                raise GrokAPIError(message, monitor)
            try:
                body = response.json()
            except (ValueError, json.JSONDecodeError) as exc:
                monitor = _monitor(
                    model=model, duration_ms=elapsed_ms, status="invalid_json", attempts=attempts
                )
                raise GrokAPIError("Grok returned an invalid JSON response.", monitor) from exc
            if not isinstance(body, dict):
                monitor = _monitor(
                    model=model, duration_ms=elapsed_ms, status="invalid_response", attempts=attempts
                )
                raise GrokAPIError("Grok returned an unsupported response shape.", monitor)
            body["_usage_monitor"] = _monitor(
                model=str(body.get("model") or model),
                usage=body.get("usage"),
                duration_ms=elapsed_ms,
                status="success",
                attempts=attempts,
            )
            return body
