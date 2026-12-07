"""Unit tests for graceful fallback in nodes/verify.py."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroroute.nodes import verify as verify_mod
from neuroroute.providers import ProviderConfigError, ProviderError, ProviderRateLimitError


def test_verify_fallback_on_provider_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    async def raise_config_error(*args, **kwargs):
        raise ProviderConfigError("GEMINI_API_KEY environment variable is not set.")

    monkeypatch.setattr(verify_mod, "call_provider", raise_config_error)

    res = asyncio.run(
        verify_mod.run_verify(
            question="What is 2 + 2?",
            answer="4",
            evidence="2 + 2 = 4",
        )
    )

    assert res["verified"] is False
    assert res["verdict"] == "FAIL"
    assert res["confidence"] == 0.40
    assert res["reason"].startswith("verifier_unavailable:")
    assert "GEMINI_API_KEY" in res["reason"]
    assert res["tokens_in"] == 0
    assert res["tokens_out"] == 0
    assert res["provider"] == "gemini"
    assert res["model"] == "gemini-3.5-flash-lite"
    assert res["when"] == "fail"


def test_verify_fallback_on_provider_rate_limit_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def raise_rate_limit(*args, **kwargs):
        raise ProviderRateLimitError("Gemini rate limit (HTTP 429) exceeded after retries.")

    monkeypatch.setattr(verify_mod, "call_provider", raise_rate_limit)

    res = asyncio.run(
        verify_mod.run_verify(
            question="Verify tax calculation",
            answer="306.0",
            evidence="Tool result: 306.0",
            config={"provider": "gemini", "model": "gemini-2.0-flash"},
        )
    )
    assert res["verified"] is False
    assert res["verdict"] == "FAIL"
    assert res["confidence"] == 0.40
    assert "verifier_unavailable:" in res["reason"]
    assert res["when"] == "fail"

    async def raise_provider_error(*args, **kwargs):
        raise ProviderError("Gemini server error HTTP 503")

    monkeypatch.setattr(verify_mod, "call_provider", raise_provider_error)
    res2 = asyncio.run(verify_mod.run_verify(question="Q", answer="A"))
    assert res2["verified"] is False
    assert res2["confidence"] == 0.40
    assert "HTTP 503" in res2["reason"]


def test_verify_fallback_on_unexpected_httpx_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def raise_httpx_timeout(*args, **kwargs):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(verify_mod, "call_provider", raise_httpx_timeout)

    res = asyncio.run(verify_mod.run_verify(question="Q", answer="A"))
    assert res["verified"] is False
    assert res["verdict"] == "FAIL"
    assert res["confidence"] == 0.40
    assert res["reason"].startswith("verifier_unavailable:")
    assert res["tokens_in"] == 0
    assert res["tokens_out"] == 0
    assert res["when"] == "fail"
