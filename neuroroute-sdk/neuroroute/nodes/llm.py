"""LLM execution node supporting single calls and 3x parallel self-consistency sampling."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from typing import Any

from ..providers import call_provider

_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"\w+")


def _normalize_answer(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _jaccard_similarity(a: str, b: str) -> float:
    ta = set(_TOKEN_RE.findall(a.lower()))
    tb = set(_TOKEN_RE.findall(b.lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _select_consistent_answer(samples: list[str]) -> tuple[str, float]:
    """Choose the most consistent answer across parallel samples and score agreement."""
    if not samples:
        return "", 0.0
    if len(samples) == 1:
        return samples[0], 0.85

    normalized = [_normalize_answer(s) for s in samples]
    counts = Counter(normalized)
    top_norm, top_count = counts.most_common(1)[0]

    # Exact normalized majority vote.
    if top_count > 1:
        idx = normalized.index(top_norm)
        agreement = top_count / len(samples)
        return samples[idx], round(agreement, 4)

    # Otherwise score by average pairwise token Jaccard similarity.
    avg_sims: list[float] = []
    for i, s_i in enumerate(samples):
        sims = [
            _jaccard_similarity(s_i, s_j)
            for j, s_j in enumerate(samples)
            if i != j
        ]
        avg_sims.append(sum(sims) / len(sims) if sims else 0.0)

    best_idx = max(range(len(samples)), key=lambda i: avg_sims[i])
    return samples[best_idx], round(max(0.0, min(1.0, avg_sims[best_idx])), 4)


def _compose_prompt(
    query: str,
    context: str | None = None,
    tool_result: Any = None,
) -> str:
    parts: list[str] = []
    if context:
        parts.append(f"Retrieved Context:\n{context}")
    if tool_result is not None:
        parts.append(f"Tool Evaluation Result:\n{tool_result}")
    parts.append(f"Question:\n{query}")
    return "\n\n".join(parts)


async def run_llm(
    query: str,
    config: dict[str, Any] | None = None,
    context: str | None = None,
    tool_result: Any = None,
    system: str | None = None,
) -> dict[str, Any]:
    """Run single or parallel self-consistency LLM calls via the configured provider."""
    cfg = config or {}
    provider = str(cfg.get("provider", "groq"))
    model = str(cfg.get("model", "llama-3.1-8b-instant"))
    samples = max(1, int(cfg.get("samples", 1)))
    temperature = float(cfg.get("temp", cfg.get("temperature", 0.2 if samples == 1 else 0.7)))
    max_tokens = int(cfg.get("max_tokens", 1024))
    timeout_s = float(cfg.get("timeout_s", 10.0))

    prompt = _compose_prompt(query, context=context, tool_result=tool_result)

    if samples == 1:
        resp = await call_provider(
            provider,
            prompt=prompt,
            system=system,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        return {
            "answer": resp["text"],
            "tokens_in": int(resp["tokens_in"]),
            "tokens_out": int(resp["tokens_out"]),
            "provider": provider,
            "model": resp["model"],
            "confidence": 0.85,
            "agreement": 1.0,
            "samples": [resp["text"]],
            "when": "always",
        }

    tasks = [
        call_provider(
            provider,
            prompt=prompt,
            system=system,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        for _ in range(samples)
    ]
    responses = await asyncio.gather(*tasks)

    sample_texts = [r["text"] for r in responses]
    best_answer, agreement = _select_consistent_answer(sample_texts)
    total_in = sum(int(r["tokens_in"]) for r in responses)
    total_out = sum(int(r["tokens_out"]) for r in responses)
    used_model = responses[0]["model"] if responses else model

    return {
        "answer": best_answer,
        "tokens_in": total_in,
        "tokens_out": total_out,
        "provider": provider,
        "model": used_model,
        "confidence": agreement,
        "agreement": agreement,
        "samples": sample_texts,
        "when": "always",
    }
