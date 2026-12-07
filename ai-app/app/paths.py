"""Client-owned LLM, RAG, and Tool execution paths for AI App."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from neuroroute.nodes.guardrail import run_guardrail
from neuroroute.nodes.retrieve import LocalBM25Retriever
from neuroroute.nodes.tools import extract_math_expression, safe_eval_expr
from neuroroute.providers import call_provider
from neuroroute.providers.groq import token_callback_context
from neuroroute.telemetry import compute_cost_usd


class AppPaths:
    """Owns the client app's fast LLM, RAG, and Tool+Verifier execution paths."""

    def __init__(self, docs_dir: Path) -> None:
        self.retriever = LocalBM25Retriever(docs_dir)

    async def check_safety(self, query: str) -> dict[str, Any]:
        return await run_guardrail(query, {"block_injection": True, "flag_pii": True, "block_pii": True})

    def search_docs(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        return self.retriever.search(query, top_k=top_k)

    async def execute_path_a(
        self,
        query: str,
        on_token: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """Fast path: small model (openai/gpt-oss-20b) for simple queries."""
        t0 = time.perf_counter()
        with token_callback_context(on_token):
            resp = await call_provider(
                "groq",
                prompt=query,
                model="openai/gpt-oss-20b",
                temperature=0.2,
                max_tokens=1024,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        t_in = int(resp.get("tokens_in", 0))
        t_out = int(resp.get("tokens_out", 0))
        model = str(resp.get("model") or "openai/gpt-oss-20b")
        return {
            "answer": str(resp.get("text", "")),
            "model": model,
            "tokens_in": t_in,
            "tokens_out": t_out,
            "cost_usd": compute_cost_usd("groq", model, t_in, t_out),
            "latency_ms": latency_ms,
        }

    async def execute_path_b(
        self,
        query: str,
        docs: list[dict[str, Any]],
        on_token: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """RAG + strong model path owned by AI App."""
        t0 = time.perf_counter()
        context = "\n\n".join(
            f"[{d['source']} | score={d['score']}]\n{d['text']}" for d in docs
        )
        prompt = (
            f"Retrieved Context:\n{context}\n\nQuestion:\n{query}"
            if context
            else query
        )
        with token_callback_context(on_token):
            resp = await call_provider(
                "groq",
                prompt=prompt,
                system="Answer accurately using the provided context when relevant. If the context contradicts a claim, correct it clearly.",
                model="openai/gpt-oss-120b",
                temperature=0.2,
                max_tokens=1536,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        t_in = int(resp.get("tokens_in", 0))
        t_out = int(resp.get("tokens_out", 0))
        model = str(resp.get("model") or "openai/gpt-oss-120b")
        return {
            "answer": str(resp.get("text", "")),
            "model": model,
            "tokens_in": t_in,
            "tokens_out": t_out,
            "cost_usd": compute_cost_usd("groq", model, t_in, t_out),
            "latency_ms": latency_ms,
        }

    async def execute_path_c(
        self,
        query: str,
        docs: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """Tool/AST math + strong LLM path owned by AI App."""
        t0 = time.perf_counter()
        parts: list[str] = []
        if docs:
            ctx = "\n\n".join(f"[{d['source']}]\n{d['text']}" for d in docs)
            parts.append(f"Retrieved Context:\n{ctx}")

        expr = extract_math_expression(query)
        if expr:
            try:
                val = safe_eval_expr(expr)
                parts.append(f"Calculator Tool Result ({expr}): {val}")
            except Exception:
                pass
        parts.append(f"Question:\n{query}")

        with token_callback_context(on_token):
            resp = await call_provider(
                "groq",
                prompt="\n\n".join(parts),
                model="openai/gpt-oss-120b",
                temperature=0.1,
                max_tokens=1536,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        t_in = int(resp.get("tokens_in", 0))
        t_out = int(resp.get("tokens_out", 0))
        model = str(resp.get("model") or "openai/gpt-oss-120b")
        return {
            "answer": str(resp.get("text", "")),
            "model": model,
            "tokens_in": t_in,
            "tokens_out": t_out,
            "cost_usd": compute_cost_usd("groq", model, t_in, t_out),
            "latency_ms": latency_ms,
        }
