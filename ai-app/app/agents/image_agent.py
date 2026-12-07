"""Image Agent: real multimodal vision analysis via Gemini."""

from __future__ import annotations

import base64
import os
import time
from typing import Any

import httpx

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


async def analyze_image(
    image_bytes: bytes,
    prompt: str,
    mime_type: str = "image/png",
    model: str = "gemini-3.5-flash-lite",
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Analyze an uploaded image with a prompt using Gemini Vision."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")

    b64_data = base64.b64encode(image_bytes).decode("ascii")
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt or "Describe this image in detail."},
                    {"inline_data": {"mime_type": mime_type, "data": b64_data}},
                ]
            }
        ]
    }

    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s)) as client:
        resp = await client.post(
            url,
            params={"key": api_key},
            json=payload,
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini Vision error HTTP {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    candidates = data.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    text = "".join(str(p.get("text", "")) for p in parts).strip()
    usage = data.get("usageMetadata") or {}
    return {
        "answer": text,
        "model": model,
        "tokens_in": int(usage.get("promptTokenCount") or 0),
        "tokens_out": int(usage.get("candidatesTokenCount") or 0),
        "latency_ms": latency_ms,
    }
