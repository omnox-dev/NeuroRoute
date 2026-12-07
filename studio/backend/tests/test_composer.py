"""Unit tests for dynamic per-query Model/Tool Graph generation."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from neuroroute.composer import allocate_budget, compose_query_graph
from neuroroute.schema import Tier0Vector


def test_compose_easy_query_graph() -> None:
    vec = Tier0Vector(
        reasoning_depth=0.12,
        needs_retrieval=0.05,
        needs_tool=0.02,
        domain_risk=0.03,
        confidence=0.92,
        recommended_path="path_a",
    )
    pipe = compose_query_graph(vec)
    ids = [n.id for n in pipe.nodes]
    assert ids == ["cache_1", "guard_1", "tier0_1", "llm_a", "gate_a", "llm_b"]


def test_compose_retrieval_only_graph() -> None:
    vec = Tier0Vector(
        reasoning_depth=0.35,
        needs_retrieval=0.85,
        needs_tool=0.04,
        domain_risk=0.05,
        confidence=0.88,
        recommended_path="path_b",
    )
    pipe = compose_query_graph(vec)
    ids = [n.id for n in pipe.nodes]
    assert ids == ["cache_1", "guard_1", "tier0_1", "ret_b", "llm_b"]


def test_compose_hybrid_retrieval_plus_tool_graph() -> None:
    vec = Tier0Vector(
        reasoning_depth=0.65,
        needs_retrieval=0.78,
        needs_tool=0.82,
        domain_risk=0.10,
        confidence=0.85,
        recommended_path="path_c",
    )
    pipe = compose_query_graph(vec)
    ids = [n.id for n in pipe.nodes]
    assert ids == ["cache_1", "guard_1", "tier0_1", "ret_b", "tool_c", "llm_c", "ver_c"]
    edge_pairs = [(e.source, e.target) for e in pipe.edges]
    assert ("ret_b", "tool_c") in edge_pairs
    assert ("tool_c", "llm_c") in edge_pairs
    assert ("llm_c", "ver_c") in edge_pairs


def test_allocate_budget_tiers() -> None:
    low_vec = Tier0Vector(
        reasoning_depth=0.15, needs_retrieval=0.05, needs_tool=0.0, domain_risk=0.02, confidence=0.9, recommended_path="path_a"
    )
    mid_vec = Tier0Vector(
        reasoning_depth=0.45, needs_retrieval=0.60, needs_tool=0.0, domain_risk=0.05, confidence=0.85, recommended_path="path_b"
    )
    high_vec = Tier0Vector(
        reasoning_depth=0.75, needs_retrieval=0.10, needs_tool=0.80, domain_risk=0.70, confidence=0.9, recommended_path="path_c"
    )
    assert allocate_budget(low_vec)["budget_tier"] == "low"
    assert allocate_budget(low_vec)["max_tokens"] == 256
    assert allocate_budget(mid_vec)["budget_tier"] == "mid"
    assert allocate_budget(mid_vec)["max_tokens"] == 512
    assert allocate_budget(high_vec)["budget_tier"] == "high"
    assert allocate_budget(high_vec)["max_tokens"] == 1024


def test_dynamic_pipeline_budget_exhausted(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import json
    from unittest.mock import patch
    from neuroroute.engine import GraphExecutor
    from neuroroute.nodes.cache import ResponseCache
    from neuroroute.telemetry import TraceStore

    graph_path = tmp_path / "graph.json"
    repo_graph = BACKEND_DIR.parent / "neuroroute.graph.json"
    graph_path.write_text(repo_graph.read_text(encoding="utf-8"), encoding="utf-8")

    # Force a zero-dollar budget ceiling so verifier is skipped with budget_exhausted
    monkeypatch.setattr(
        "neuroroute.composer.allocate_budget",
        lambda _v: {"budget_tier": "high", "budget_usd": 0.000001, "max_tokens": 256, "top_k": 3, "samples": 1},
    )

    async def _fake_call(*args, **kwargs):
        return {
            "text": "The computed result is 4.",
            "tokens_in": 200,
            "tokens_out": 50,
            "model": "openai/gpt-oss-120b",
            "raw_usage": {},
        }

    ex = GraphExecutor(graph=graph_path, cache=ResponseCache(), trace_store=TraceStore(tmp_path / "t.db"))
    with patch("neuroroute.nodes.llm.call_provider", side_effect=_fake_call):
        res = asyncio.run(ex.run("Compute 2 + 2", pipeline_name="dynamic", persist=False))

    assert res.budget_tier == "high"
    assert res.budget_usd == 0.000001
    assert res.stop_reason == "budget_exhausted"
    assert res.answer == "The computed result is 4."
