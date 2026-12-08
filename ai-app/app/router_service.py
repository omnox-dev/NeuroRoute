"""NeuroRoute SDK router-only integration for AI App."""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from neuroroute import NeuroRoute, TraceRecord, TraceStep

from .paths import AppPaths

APP_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = APP_ROOT / "docs"

_router: Optional[NeuroRoute] = None
_paths: Optional[AppPaths] = None


def _find_env_path() -> Optional[Path]:
    for candidate in (
        APP_ROOT / ".env",
        APP_ROOT.parent / "neuro" / ".env",
    ):
        if candidate.is_file():
            return candidate
    return None


def get_router() -> NeuroRoute:
    """Return singleton NeuroRoute instance used as AI App's <1 ms router + trace store."""
    global _router
    if _router is None:
        _router = NeuroRoute(
            corpus_dir=DOCS_DIR,
            env_path=_find_env_path(),
        )
    return _router


def get_paths() -> AppPaths:
    """Return singleton AppPaths owning AI App's LLM, RAG, and Tool execution."""
    global _paths
    if _paths is None:
        _paths = AppPaths(DOCS_DIR)
    return _paths


async def execute_app_query(
    query: str,
    pipeline: str = "auto",
    on_token: Any = None,
) -> dict[str, Any]:
    """Classify via NeuroRoute SDK, then execute AI App's own Path A/B/C handlers."""
    nr = get_router()
    if pipeline == "dynamic":
        res = await nr.arun(query, pipeline="dynamic", persist=True)
        return res.model_dump()

    paths = get_paths()
    t_start = time.perf_counter()
    trace_id = f"app_{uuid.uuid4().hex[:12]}"

    safety = await paths.check_safety(query)
    if safety.get("blocked"):
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        record = TraceRecord(
            trace_id=trace_id,
            pipeline="router_only",
            query=query,
            path_taken="C",
            final_model=None,
            answer="Blocked by guardrail: unsafe or sensitive input.",
            confidence=1.0,
            total_latency_ms=total_ms,
            status="blocked",
        )
        nr.executor.trace_store.save_trace(record)
        return {
            "trace_id": trace_id,
            "pipeline": "router_only",
            "answer": record.answer,
            "model": None,
            "path_taken": "C",
            "confidence": 1.0,
            "total_tokens_in": 0,
            "total_tokens_out": 0,
            "total_cost_usd": 0.0,
            "total_latency_ms": total_ms,
        }

    decision = nr.classify(query)
    rec_path = decision.recommended_path

    steps: list[TraceStep] = [
        TraceStep(node_id="guard_1", node_type="guardrail", latency_ms=0.2, status="ok"),
        TraceStep(
            node_id="tier0_1",
            node_type="tier0_classifier",
            latency_ms=decision.latency_ms,
            status="ok",
        ),
    ]

    if rec_path == "path_c":
        t_ret = time.perf_counter()
        docs = paths.search_docs(query, top_k=2)
        if docs:
            steps.append(
                TraceStep(
                    node_id="ret_b",
                    node_type="retrieve",
                    latency_ms=round((time.perf_counter() - t_ret) * 1000.0, 2),
                    status="ok",
                )
            )
        steps.append(TraceStep(node_id="tool_c", node_type="tool", latency_ms=0.5, status="ok"))
        out = await paths.execute_path_c(query, docs=docs, on_token=on_token)
        path_label = "C"
        llm_node_id = "llm_c"
    elif rec_path == "path_b":
        t_ret = time.perf_counter()
        docs = paths.search_docs(query, top_k=3)
        steps.append(
            TraceStep(
                node_id="ret_b",
                node_type="retrieve",
                latency_ms=round((time.perf_counter() - t_ret) * 1000.0, 2),
                status="ok",
            )
        )
        out = await paths.execute_path_b(query, docs=docs, on_token=on_token)
        path_label = "B"
        llm_node_id = "llm_b"
    else:
        out = await paths.execute_path_a(query, on_token=on_token)
        path_label = "A"
        llm_node_id = "llm_a"

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    steps.append(
        TraceStep(
            node_id=llm_node_id,
            node_type="llm",
            model=out["model"],
            tokens_in=out["tokens_in"],
            tokens_out=out["tokens_out"],
            cost_usd=out["cost_usd"],
            latency_ms=out["latency_ms"],
            status="ok",
        )
    )
    record = TraceRecord(
        trace_id=trace_id,
        pipeline="router_only",
        query=query,
        path_taken=path_label,
        final_model=out["model"],
        answer=out["answer"],
        confidence=decision.confidence,
        hops=len(steps),
        total_tokens_in=out["tokens_in"],
        total_tokens_out=out["tokens_out"],
        total_cost_usd=out["cost_usd"],
        total_latency_ms=total_ms,
        status="ok",
        tier0=decision,
        steps=steps,
    )
    nr.executor.trace_store.save_trace(record)
    return {
        "trace_id": trace_id,
        "pipeline": "router_only",
        "answer": out["answer"],
        "model": out["model"],
        "path_taken": path_label,
        "confidence": decision.confidence,
        "total_tokens_in": out["tokens_in"],
        "total_tokens_out": out["tokens_out"],
        "total_cost_usd": out["cost_usd"],
        "total_latency_ms": total_ms,
        "tier0": decision.model_dump(),
    }


async def stream_app_query(query: str, pipeline: str = "auto") -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Stream token deltas and final metadata for AI App."""
    if pipeline == "dynamic":
        nr = get_router()
        async for ev in nr.astream(query, pipeline="dynamic"):
            yield ev
        return

    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

    async def _on_token(delta: str) -> None:
        await queue.put(("token", {"delta": delta}))

    async def _runner() -> None:
        try:
            result = await execute_app_query(query, pipeline=pipeline, on_token=_on_token)
            await queue.put(("final", result))
        except Exception as exc:
            await queue.put(("error", {"error": str(exc)}))
        finally:
            await queue.put(None)

    task = asyncio.create_task(_runner())
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item
    finally:
        await task
