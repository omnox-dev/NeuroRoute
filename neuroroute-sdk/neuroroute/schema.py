"""Pydantic v2 contract schemas for NeuroRoute graph, routing, telemetry, and API."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


NodeType = Literal[
    "cache",
    "guardrail",
    "tier0_classifier",
    "llm",
    "confidence_gate",
    "retrieve",
    "tool",
    "verifier",
]


class GraphDefaults(BaseModel):
    """Global safety and execution defaults for all pipelines in a graph."""

    max_hops: int = 6
    max_escalations: int = 2
    timeout_ms: int = 10000
    confidence_threshold: float = 0.75


class NodeConfig(BaseModel):
    """Single node definition in a routing pipeline DAG."""

    id: str = Field(min_length=1)
    type: NodeType
    config: dict[str, Any] = Field(default_factory=dict)


class EdgeConfig(BaseModel):
    """Directed edge between two nodes in a pipeline."""

    model_config = ConfigDict(populate_by_name=True)

    source: str = Field(alias="from", min_length=1)
    target: str = Field(alias="to", min_length=1)
    when: str = "always"


class PipelineConfig(BaseModel):
    """Named routing pipeline with an entry node, nodes, and directed edges."""

    entry: str = Field(min_length=1)
    nodes: list[NodeConfig] = Field(default_factory=list)
    edges: list[EdgeConfig] = Field(default_factory=list)


class GraphConfig(BaseModel):
    """Top-level canonical neuroroute.graph.json schema."""

    version: str = "1.0"
    defaults: GraphDefaults = Field(default_factory=GraphDefaults)
    pipelines: dict[str, PipelineConfig] = Field(default_factory=dict)


class Tier0Vector(BaseModel):
    """Output feature/probability vector from the local <15 ms Tier 0 classifier."""

    reasoning_depth: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_retrieval: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_tool: float = Field(default=0.0, ge=0.0, le=1.0)
    domain_risk: float = Field(default=0.0, ge=0.0, le=1.0)
    recommended_path: Literal["path_a", "path_b", "path_c"] = "path_a"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = 0.0
    flags: dict[str, Any] = Field(default_factory=dict)


class TraceStep(BaseModel):
    """Per-node execution telemetry recorded by the traced() decorator."""

    node_id: str
    node_type: str = ""
    status: str = "ok"
    start_ms: float = 0.0
    end_ms: float = 0.0
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    provider: Optional[str] = None
    model: Optional[str] = None
    wasted: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class TraceRecord(BaseModel):
    """Full end-to-end execution trace persisted to SQLite."""

    trace_id: str
    pipeline: str = "auto"
    query: str = ""
    path_taken: str = ""
    final_model: Optional[str] = None
    answer: str = ""
    confidence: float = 0.0
    escalations: int = 0
    hops: int = 0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_cost_usd: float = 0.0
    wasted_cost_usd: float = 0.0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_latency_ms: float = 0.0
    status: str = "ok"
    tier0: Optional[Tier0Vector] = None
    steps: list[TraceStep] = Field(default_factory=list)
    created_at: Optional[str] = None


class RouteRequest(BaseModel):
    """Request payload for POST /route."""

    query: str = Field(min_length=1)
    pipeline: str = "auto"
    context: Optional[dict[str, Any]] = None
    stream: bool = False


class RouteResponse(BaseModel):
    """Response payload for POST /route."""

    trace_id: str
    pipeline: str
    answer: str
    model: Optional[str] = None
    path_taken: str = ""
    confidence: float = 0.0
    escalations: int = 0
    total_cost_usd: float = 0.0
    wasted_cost_usd: float = 0.0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_latency_ms: float = 0.0
    budget_tier: Optional[str] = None
    budget_usd: Optional[float] = None
    stop_reason: Optional[str] = None
    tier0: Optional[Tier0Vector] = None
    steps: list[TraceStep] = Field(default_factory=list)


class ChatMessage(BaseModel):
    """OpenAI-compatible chat message."""

    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible request payload for POST /v1/chat/completions."""

    model: str = "neuroroute/auto"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False


def resolve_bundled_asset(repo_candidate: "Path", asset_rel: str) -> "Path":
    """Return repo_candidate if present, else fall back to packaged neuroroute/assets."""
    import importlib.util
    from pathlib import Path

    if repo_candidate.exists():
        return repo_candidate
    spec = importlib.util.find_spec("neuroroute")
    if spec and spec.submodule_search_locations:
        pkg_asset = Path(next(iter(spec.submodule_search_locations))) / "assets" / asset_rel
        if pkg_asset.exists():
            return pkg_asset
    return repo_candidate
