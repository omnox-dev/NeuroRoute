"""Integration tests for AI App (RAG + Chat + Voice + Image + NeuroRoute)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import httpx

import app.main as app_main


def test_health_and_docs_loaded() -> None:
    assert app_main.get_router().executor.retriever.corpus_dir == app_main.DOCS_DIR
    async def _run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_main.app),
            base_url="http://test",
        ) as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            assert body["docs_count"] == 3

    asyncio.run(_run())


def test_chat_and_traces_with_neuroroute(tmp_path: Path) -> None:
    async def _fake_call_provider(*args, **kwargs):
        return {
            "text": "The upload limits are 15 MB for voice and 10 MB for images.",
            "tokens_in": 45,
            "tokens_out": 15,
            "model": "openai/gpt-oss-120b",
            "raw_usage": {},
        }

    async def _run() -> None:
        with patch("app.paths.call_provider", side_effect=_fake_call_provider):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_main.app),
                base_url="http://test",
            ) as client:
                chat_resp = await client.post(
                    "/api/chat",
                    json={
                        "query": "According to security_guidelines.md, what are the upload size limits?",
                        "pipeline": "auto",
                    },
                )
                assert chat_resp.status_code == 200
                data = chat_resp.json()
                assert "15 MB" in data["answer"]
                assert data["total_tokens_in"] == 45
                assert data["total_tokens_out"] == 15

                traces_resp = await client.get("/api/traces")
                assert traces_resp.status_code == 200
                assert traces_resp.json()["total"] >= 1

    asyncio.run(_run())


def test_voice_and_image_agents() -> None:
    async def _fake_stt(**kwargs):
        return {"text": "What is the capital of Japan?", "model": "whisper-large-v3-turbo", "latency_ms": 120.0}

    async def _fake_llm(*args, **kwargs):
        return {
            "text": "Tokyo",
            "tokens_in": 20,
            "tokens_out": 5,
            "model": "openai/gpt-oss-20b",
            "raw_usage": {},
        }

    async def _fake_vision(**kwargs):
        return {
            "answer": "A system architecture diagram.",
            "model": "gemini-2.5-flash",
            "tokens_in": 258,
            "tokens_out": 12,
            "latency_ms": 340.0,
        }

    async def _run() -> None:
        with patch("app.main.transcribe_audio", side_effect=_fake_stt), patch(
            "app.paths.call_provider", side_effect=_fake_llm
        ), patch("app.main.analyze_image", side_effect=_fake_vision):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_main.app),
                base_url="http://test",
            ) as client:
                v_resp = await client.post(
                    "/api/voice",
                    files={"audio": ("clip.webm", b"fake-audio-bytes", "audio/webm")},
                    data={"pipeline": "auto"},
                )
                assert v_resp.status_code == 200
                v_data = v_resp.json()
                assert v_data["transcript"] == "What is the capital of Japan?"
                assert v_data["route"]["answer"] == "Tokyo"

                i_resp = await client.post(
                    "/api/image",
                    files={"image": ("diagram.png", b"fake-png-bytes", "image/png")},
                    data={"prompt": "Describe this diagram"},
                )
                assert i_resp.status_code == 200
                assert i_resp.json()["answer"] == "A system architecture diagram."

    asyncio.run(_run())
