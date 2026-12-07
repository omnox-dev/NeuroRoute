"""Async Gemini API client with per-call timeouts and HTTP 429 exponential backoff."""

from __future__ import annotations

import asyncio
import os
import random
from typing import Any

import httpx

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _build_contents(
    prompt: str | None,
    messages: list[dict[str, str]] | None,
    system: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    system_parts: list[str] = [system] if system else []
    contents: list[dict[str, Any]] = []

    if messages is not None:
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_parts.append(content)
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append({"role": gemini_role, "parts": [{"text": content}]})
    elif prompt is not None:
        contents.append({"role": "user", "parts": [{"text": prompt}]})
    else:
        raise ValueError("Either 'prompt' or 'messages' must be provided.")

    sys_instruction = (
        {"parts": [{"text": "\n".join(system_parts)}]} if system_parts else None
    )
    return contents, sys_instruction


def _retry_delay(attempt: int, retry_after: str | None, base_delay: float = 0.5) -> float:
    if retry_after:
        try:
            return max(0.05, float(retry_after))
        except ValueError:
            pass
    jitter = random.uniform(0.0, 0.25)
    return base_delay * (2**attempt) + jitter


async def call_gemini(
    *,
    prompt: str | None = None,
    messages: list[dict[str, str]] | None = None,
    system: str | None = None,
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout_s: float = 10.0,
    max_retries: int = 3,
    api_key: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Call Gemini generateContent API and return standardized usage and text."""
    from . import ProviderConfigError, ProviderError, ProviderRateLimitError

    key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ProviderConfigError("GEMINI_API_KEY environment variable is not set.")

    contents, sys_instruction = _build_contents(prompt, messages, system)
    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if sys_instruction is not None:
        payload["systemInstruction"] = sys_instruction

    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    headers = {
        "x-goog-api-key": key,
        "Content-Type": "application/json",
    }

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s))
    try:
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = await http_client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=timeout_s,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < max_retries:
                    await asyncio.sleep(_retry_delay(attempt, None))
                    continue
                raise ProviderError(f"Gemini request failed after {max_retries + 1} attempts: {exc}") from exc

            if resp.status_code == 429:
                if attempt < max_retries:
                    await asyncio.sleep(_retry_delay(attempt, resp.headers.get("Retry-After")))
                    continue
                raise ProviderRateLimitError("Gemini rate limit (HTTP 429) exceeded after retries.")

            if resp.status_code >= 500:
                if attempt < max_retries:
                    await asyncio.sleep(_retry_delay(attempt, resp.headers.get("Retry-After")))
                    continue
                raise ProviderError(f"Gemini server error HTTP {resp.status_code}: {resp.text[:300]}")

            if resp.status_code >= 400:
                raise ProviderError(f"Gemini client error HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            candidates = data.get("candidates") or []
            text = ""
            if candidates:
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = "".join(str(p.get("text", "")) for p in parts)

            usage_meta = data.get("usageMetadata") or {}
            tokens_in = int(usage_meta.get("promptTokenCount") or 0)
            tokens_out = int(usage_meta.get("candidatesTokenCount") or 0)
            return {
                "text": text,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "model": data.get("modelVersion") or model,
                "raw_usage": usage_meta,
            }

        raise ProviderError(f"Gemini request failed: {last_exc}")
    finally:
        if owns_client:
            await http_client.aclose()
