"""Voice Agent: real speech-to-text via Groq Whisper before NeuroRoute routing."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


async def transcribe_audio(
    audio_bytes: bytes,
    filename: str = "audio.webm",
    content_type: str = "audio/webm",
    model: str = "whisper-large-v3-turbo",
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Transcribe uploaded audio bytes using Groq Whisper."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    if not audio_bytes:
        raise ValueError("Uploaded audio file is empty.")

    t0 = time.perf_counter()
    headers = {"Authorization": f"Bearer {api_key}"}
    files = {"file": (filename, audio_bytes, content_type)}
    data = {"model": model}

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s)) as client:
        resp = await client.post(
            GROQ_TRANSCRIPTION_URL,
            headers=headers,
            files=files,
            data=data,
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if resp.status_code >= 400:
        raise RuntimeError(f"Groq Whisper error HTTP {resp.status_code}: {resp.text[:300]}")

    payload = resp.json()
    text = str(payload.get("text", "")).strip()
    return {
        "text": text,
        "model": model,
        "latency_ms": latency_ms,
    }
