"""Independent Gemini verifier node seeing only question, evidence, and answer."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from ..providers import ProviderError, call_provider

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _parse_verdict(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            verdict = str(data.get("verdict", "FAIL")).upper()
            verified = verdict == "PASS"
            conf = float(data.get("confidence", 0.8 if verified else 0.3))
            reason = str(data.get("reason", ""))
            return {
                "verified": verified,
                "verdict": "PASS" if verified else "FAIL",
                "confidence": max(0.0, min(1.0, conf)),
                "reason": reason,
            }
    except (ValueError, TypeError):
        pass

    upper = cleaned.upper()
    verified = "PASS" in upper and "FAIL" not in upper
    return {
        "verified": verified,
        "verdict": "PASS" if verified else "FAIL",
        "confidence": 0.75 if verified else 0.35,
        "reason": cleaned[:300],
    }


async def run_verify(
    question: str,
    answer: str,
    evidence: str = "",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify an answer independently using only question, evidence, and answer."""
    cfg = config or {}
    provider = str(cfg.get("provider", "gemini"))
    model = str(cfg.get("model", "gemini-3.5-flash-lite"))
    timeout_s = float(cfg.get("timeout_s", 10.0))

    system_prompt = (
        "You are an independent answer verifier. Judge whether the proposed answer "
        "is accurate and supported by the provided evidence (if any). "
        'Respond strictly in JSON: {"verdict": "PASS" or "FAIL", "confidence": 0.0-1.0, "reason": "brief explanation"}.'
    )
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Evidence:\n{evidence or 'None provided'}\n\n"
        f"Proposed Answer:\n{answer}"
    )

    try:
        resp = await call_provider(
            provider,
            prompt=user_prompt,
            system=system_prompt,
            model=model,
            temperature=0.0,
            max_tokens=512,
            timeout_s=timeout_s,
        )
    except (ProviderError, httpx.HTTPError) as exc:
        return {
            "verified": False,
            "verdict": "FAIL",
            "confidence": 0.40,
            "reason": f"verifier_unavailable: {exc}",
            "tokens_in": 0,
            "tokens_out": 0,
            "provider": provider,
            "model": model,
            "when": "fail",
        }

    parsed = _parse_verdict(resp["text"])
    return {
        "verified": parsed["verified"],
        "verdict": parsed["verdict"],
        "confidence": parsed["confidence"],
        "reason": parsed["reason"],
        "tokens_in": int(resp["tokens_in"]),
        "tokens_out": int(resp["tokens_out"]),
        "provider": provider,
        "model": resp["model"],
        "when": "pass" if parsed["verified"] else "fail",
    }
