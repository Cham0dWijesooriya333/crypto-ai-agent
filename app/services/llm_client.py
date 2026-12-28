from __future__ import annotations
import json
from typing import Any
import httpx


def output_text_from_response(body: dict[str, Any]) -> str:
    direct = body.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    chunks: list[str] = []
    for item in body.get("output", []) or []:
        if item.get("type") != "message":
            continue
        for content in item.get("content", []) or []:
            if content.get("type") in {"output_text", "text"} and isinstance(content.get("text"), str):
                chunks.append(content["text"])
    if not chunks:
        raise ValueError("The model response did not contain readable output text.")
    return "\n".join(chunks).strip()


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Model response was not valid JSON.")
    value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Model response JSON must be an object.")
    return value


def extract_citations(body: dict[str, Any]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    for item in body.get("output", []) or []:
        for content in item.get("content", []) or []:
            for annotation in content.get("annotations", []) or []:
                url = annotation.get("url") or annotation.get("uri")
                title = annotation.get("title") or annotation.get("text") or url
                if url and isinstance(url, str) and url.startswith(("http://", "https://")):
                    found.append({"title": str(title)[:240], "url": url})
    # xAI web_search sources are nested under web_search_call.action.sources.
    for item in body.get("output", []) or []:
        candidates = list(item.get("sources", []) or [])
        action = item.get("action") or {}
        candidates.extend(action.get("sources", []) or [])
        for source in candidates:
            if not isinstance(source, dict):
                continue
            url = source.get("url") or source.get("uri")
            if url and isinstance(url, str) and url.startswith(("http://", "https://")):
                found.append({"title": str(source.get("title") or url)[:240], "url": url})
    unique = {}
    for source in found:
        unique[source["url"]] = source
    return list(unique.values())[:20]


async def create_response(
    *, base_url: str, api_key: str, model: str, payload: dict[str, Any], timeout: int
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=20.0)) as client:
        response = await client.post(base_url.rstrip("/") + "/responses", headers=headers, json={"model": model, **payload})
        if response.is_error:
            detail = response.text[:1200]
            raise RuntimeError(f"Provider returned HTTP {response.status_code}: {detail}")
        return response.json()
