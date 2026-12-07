"""FastAPI server for the multi-modal AI Application powered by NeuroRoute."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agents.image_agent import analyze_image
from .agents.voice_agent import transcribe_audio
from .router_service import DOCS_DIR, execute_app_query, get_router, stream_app_query

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_AUDIO_BYTES = 15 * 1024 * 1024
MAX_IMAGE_BYTES = 10 * 1024 * 1024

app = FastAPI(title="NeuroRoute AI App", version="0.1.0")
get_router()
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=32768)
    pipeline: str = Field(default="auto")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "docs_dir": str(DOCS_DIR),
        "docs_count": len(list(DOCS_DIR.glob("*.md"))) if DOCS_DIR.exists() else 0,
    }


@app.post("/api/chat")
async def chat(req: ChatRequest) -> dict[str, Any]:
    try:
        return await execute_app_query(req.query, pipeline=req.pipeline)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    async def _gen():
        async for event_type, payload in stream_app_query(req.query, pipeline=req.pipeline):
            yield f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"

    return StreamingResponse(_gen(), media_type="text/event-stream")


@app.post("/api/voice")
async def voice_agent(
    audio: UploadFile = File(...),
    pipeline: str = Form("auto"),
) -> dict[str, Any]:
    audio_bytes = await audio.read()
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds 15 MB limit.")

    try:
        stt = await transcribe_audio(
            audio_bytes=audio_bytes,
            filename=audio.filename or "audio.webm",
            content_type=audio.content_type or "audio/webm",
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Voice transcription failed: {exc}") from exc

    transcript = stt["text"]
    if not transcript:
        raise HTTPException(status_code=422, detail="Transcription returned empty text.")

    routed = await execute_app_query(transcript, pipeline=pipeline)
    return {
        "transcript": transcript,
        "stt_model": stt["model"],
        "stt_latency_ms": stt["latency_ms"],
        "route": routed,
    }


@app.post("/api/image")
async def image_agent(
    image: UploadFile = File(...),
    prompt: str = Form("Describe this image and highlight any key details."),
) -> dict[str, Any]:
    image_bytes = await image.read()
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image file exceeds 10 MB limit.")

    mime_type = image.content_type or "image/png"
    try:
        vision = await analyze_image(
            image_bytes=image_bytes,
            prompt=prompt,
            mime_type=mime_type,
        )
        return vision
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Image analysis failed: {exc}") from exc


@app.get("/api/traces")
async def list_traces(limit: int = 50) -> dict[str, Any]:
    nr = get_router()
    traces = [t.model_dump() for t in nr.traces(limit=limit)]
    total = len(traces)
    total_cost = round(sum(float(t.get("total_cost_usd", 0.0)) for t in traces), 6)
    avg_latency = round(
        sum(float(t.get("total_latency_ms", 0.0)) for t in traces) / max(1, total),
        1,
    )
    path_counts = {"A": 0, "B": 0, "C": 0, "CACHE": 0}
    for t in traces:
        p = str(t.get("path_taken", "A"))
        path_counts[p] = path_counts.get(p, 0) + 1
    return {
        "total": total,
        "total_cost_usd": total_cost,
        "avg_latency_ms": avg_latency,
        "path_counts": path_counts,
        "traces": traces,
    }
