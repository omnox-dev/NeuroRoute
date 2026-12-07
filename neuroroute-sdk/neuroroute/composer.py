"""Dynamic per-query Model/Tool Graph generator validated against GraphConfig."""

from __future__ import annotations

from typing import Optional

from .schema import (
    EdgeConfig,
    GraphConfig,
    GraphDefaults,
    NodeConfig,
    PipelineConfig,
    Tier0Vector,
)
from .validator import validate_graph


def allocate_budget(vec: Tier0Vector) -> dict[str, Any]:
    """Derive per-query computational budget tier and USD ceiling from Tier 0 scores."""
    if vec.domain_risk >= 0.60 or vec.reasoning_depth >= 0.65 or vec.needs_tool >= 0.50:
        return {
            "budget_tier": "high",
            "budget_usd": 0.0010,
            "max_tokens": 1024,
            "top_k": 5,
            "samples": 1,
        }
    if vec.reasoning_depth >= 0.35 or vec.needs_retrieval >= 0.50:
        return {
            "budget_tier": "mid",
            "budget_usd": 0.0005,
            "max_tokens": 512,
            "top_k": 3,
            "samples": 1,
        }
    return {
        "budget_tier": "low",
        "budget_usd": 0.00015,
        "max_tokens": 256,
        "top_k": 2,
        "samples": 1,
    }


def compose_query_graph(
    vec: Tier0Vector,
    defaults: Optional[GraphDefaults] = None,
    *,
    retrieval_threshold: float = 0.50,
    tool_threshold: float = 0.50,
    risk_threshold: float = 0.60,
    depth_threshold: float = 0.40,
) -> PipelineConfig:
    """Dynamically compose and validate a minimal DAG for a single query."""
    d = defaults or GraphDefaults()
    budget = allocate_budget(vec)
    nodes: list[NodeConfig] = [
        NodeConfig(id="cache_1", type="cache", config={"mode": "exact_normalized"}),
        NodeConfig(id="guard_1", type="guardrail", config={"block_injection": True, "flag_pii": True, "block_pii": True}),
        NodeConfig(id="tier0_1", type="tier0_classifier", config={}),
    ]
    edges: list[EdgeConfig] = [
        EdgeConfig(**{"from": "cache_1", "to": "guard_1", "when": "miss"}),
        EdgeConfig(**{"from": "guard_1", "to": "tier0_1", "when": "pass"}),
    ]

    need_ret = vec.needs_retrieval >= retrieval_threshold
    need_tool = vec.needs_tool >= tool_threshold
    high_risk = vec.domain_risk >= risk_threshold
    deep_reasoning = vec.reasoning_depth >= depth_threshold

    tail_id = "tier0_1"
    first_edge_when = "always"

    if need_ret:
        nodes.append(NodeConfig(id="ret_b", type="retrieve", config={"top_k": budget["top_k"]}))
        edges.append(EdgeConfig(**{"from": tail_id, "to": "ret_b", "when": first_edge_when}))
        tail_id = "ret_b"

    if need_tool:
        nodes.append(NodeConfig(id="tool_c", type="tool", config={"sandbox": "restricted_ast"}))
        edges.append(EdgeConfig(**{"from": tail_id, "to": "tool_c", "when": "always"}))
        tail_id = "tool_c"

    use_large = need_ret or need_tool or high_risk or deep_reasoning
    if not use_large:
        nodes.append(
            NodeConfig(
                id="llm_a",
                type="llm",
                config={
                    "provider": "groq",
                    "model": "openai/gpt-oss-20b",
                    "samples": budget["samples"],
                    "max_tokens": budget["max_tokens"],
                    "temp": 0.2,
                },
            )
        )
        nodes.append(
            NodeConfig(
                id="gate_a",
                type="confidence_gate",
                config={"threshold": d.confidence_threshold},
            )
        )
        nodes.append(
            NodeConfig(
                id="llm_b",
                type="llm",
                config={
                    "provider": "groq",
                    "model": "openai/gpt-oss-120b",
                    "samples": 1,
                    "max_tokens": budget["max_tokens"],
                    "temp": 0.2,
                },
            )
        )
        edges.append(EdgeConfig(**{"from": tail_id, "to": "llm_a", "when": "always"}))
        edges.append(EdgeConfig(**{"from": "llm_a", "to": "gate_a", "when": "always"}))
        edges.append(EdgeConfig(**{"from": "gate_a", "to": "llm_b", "when": "escalate"}))
    else:
        llm_id = "llm_c" if (need_tool or high_risk) else "llm_b"
        nodes.append(
            NodeConfig(
                id=llm_id,
                type="llm",
                config={
                    "provider": "groq",
                    "model": "openai/gpt-oss-120b",
                    "samples": 1,
                    "max_tokens": budget["max_tokens"],
                    "temp": 0.1 if (need_tool or high_risk) else 0.2,
                },
            )
        )
        edges.append(EdgeConfig(**{"from": tail_id, "to": llm_id, "when": "always"}))
        if need_tool or high_risk:
            nodes.append(
                NodeConfig(
                    id="ver_c",
                    type="verifier",
                    config={"provider": "gemini", "model": "gemini-3.5-flash-lite"},
                )
            )
            edges.append(EdgeConfig(**{"from": llm_id, "to": "ver_c", "when": "always"}))

    pipeline = PipelineConfig(entry="cache_1", nodes=nodes, edges=edges)
    validate_graph(GraphConfig(version="1.0", defaults=d, pipelines={"dynamic": pipeline}))
    return pipeline
