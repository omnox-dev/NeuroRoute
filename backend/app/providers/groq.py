"""Async Groq API client with per-call timeouts and HTTP 429 exponential backoff."""

from __future__ import annotations

import asyncio
import os
import random
from typing import Any

import httpx

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


def _build_messages(
    prompt: str | None,
    messages: list[dict[str, str]] | None,
    system: str | None,
) -> list[dict[str, str]]:
    if messages is not None:
        built = list(messages)
        if system and not any(m.get("role") == "system" for m in built):
            built.insert(0, {"role": "system", "content": system})
        return built
    if prompt is None:
        raise ValueError("Either 'prompt' or 'messages' must be provided.")
    built: list[dict[str, str]] = []
    if system:
        built.append({"role": "system", "content": system})
    built.append({"role": "user", "content": prompt})
    return built


def _retry_delay(attempt: int, retry_after: str | None, base_delay: float = 0.5) -> float:
    if retry_after:
        try:
            return max(0.05, float(retry_after))
        except ValueError:
            pass
    jitter = random.uniform(0.0, 0.25)
    return base_delay * (2**attempt) + jitter


async def call_groq(
    *,
    prompt: str | None = None,
    messages: list[dict[str, str]] | None = None,
    system: str | None = None,
    model: str = "llama-3.1-8b-instant",
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout_s: float = 10.0,
    max_retries: int = 3,
    api_key: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Call Groq chat completions API and return standardized usage and text."""
    from . import ProviderConfigError, ProviderError, ProviderRateLimitError

    key = api_key or os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise ProviderConfigError("GROQ_API_KEY environment variable is not set.")

    payload = {
        "model": model,
        "messages": _build_messages(prompt, messages, system),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s))
    try:
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = await http_client.post(
                    GROQ_API_URL,
                    json=payload,
                    headers=headers,
                    timeout=timeout_s,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < max_retries:
                    await asyncio.sleep(_retry_delay(attempt, None))
                    continue
                raise ProviderError(f"Groq request failed after {max_retries + 1} attempts: {exc}") from exc

            if resp.status_code == 429:
                if attempt < max_retries:
                    await asyncio.sleep(_retry_delay(attempt, resp.headers.get("Retry-After")))
                    continue
                raise ProviderRateLimitError("Groq rate limit (HTTP 429) exceeded after retries.")

            if resp.status_code >= 500:
                if attempt < max_retries:
                    await asyncio.sleep(_retry_delay(attempt, resp.headers.get("Retry-After")))
                    continue
                raise ProviderError(f"Groq server error HTTP {resp.status_code}: {resp.text[:300]}")

            if resp.status_code >= 400:
                raise ProviderError(f"Groq client error HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            choices = data.get("choices") or []
            text = ""
            if choices:
                text = (choices[0].get("message") or {}).get("content") or ""
            usage = data.get("usage") or {}
            tokens_in = int(usage.get("prompt_tokens") or 0)
            tokens_out = int(usage.get("completion_tokens") or 0)
            return {
                "text": text,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "model": data.get("model") or model,
                "raw_usage": usage,
            }

        raise ProviderError(f"Groq request failed: {last_exc}")
    finally:
        if owns_client:
            await http_client.aclose()
