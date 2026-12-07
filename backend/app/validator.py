"""Graph validator enforcing DAG structure, tier escalation, and safety bounds."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from pydantic import ValidationError

from .schema import GraphConfig, NodeConfig, PipelineConfig

MAX_HOPS_LIMIT = 6
MAX_ESCALATIONS_LIMIT = 2
MAX_TIMEOUT_MS_LIMIT = 10000


class GraphValidationError(ValueError):
    """Raised when a NeuroRoute graph violates structural or safety invariants."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def get_node_tier(node: NodeConfig) -> int:
    """Return the monotonic execution tier for a node.

    Tier ordering:
      0: pre-routing filters (cache, guardrail, tier0_classifier)
      1: Path A / small model / confidence gate
      2: Path B / retrieval / tool / medium-large model
      3: Path C / high-assurance LLM / verifier
    """
    explicit_tier = node.config.get("tier")
    if isinstance(explicit_tier, int) and not isinstance(explicit_tier, bool):
        return explicit_tier

    if node.type in ("cache", "guardrail", "tier0_classifier"):
        return 0
    if node.type == "verifier":
        return 3
    if node.type == "confidence_gate":
        if node.id.endswith("_b"):
            return 2
        if node.id.endswith("_c"):
            return 3
        return 1
    if node.type in ("retrieve", "tool"):
        return 2

    # node.type == "llm"
    model = str(node.config.get("model", "")).lower()
    if node.id.endswith("_c"):
        return 3
    if node.id.endswith("_b") or "70b" in model or "versatile" in model or "large" in model:
        return 2
    if node.id.endswith("_a") or "8b" in model or "instant" in model or "small" in model:
        return 1
    return 2


def _detect_non_escalate_cycle(pipeline_name: str, pipeline: PipelineConfig) -> list[str]:
    """Detect any directed cycle among edges where when != 'escalate'."""
    adj: dict[str, list[str]] = defaultdict(list)
    for edge in pipeline.edges:
        if edge.when != "escalate":
            adj[edge.source].append(edge.target)

    # 0 = unvisited, 1 = visiting (on current recursion stack), 2 = visited
    state: dict[str, int] = {}
    errors: list[str] = []

    def dfs(node_id: str) -> bool:
        state[node_id] = 1
        for nxt in adj.get(node_id, []):
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                errors.append(
                    f"Pipeline '{pipeline_name}' contains a cycle on non-escalate edges involving '{node_id}' -> '{nxt}'"
                )
                return True
            if nxt_state == 0 and dfs(nxt):
                return True
        state[node_id] = 2
        return False

    for node in pipeline.nodes:
        if state.get(node.id, 0) == 0:
            dfs(node.id)

    return errors


def validate_pipeline(pipeline_name: str, pipeline: PipelineConfig) -> list[str]:
    """Validate a single pipeline's nodes, entry point, edges, cycles, and escalations."""
    errors: list[str] = []

    node_map: dict[str, NodeConfig] = {}
    for node in pipeline.nodes:
        if node.id in node_map:
            errors.append(f"Pipeline '{pipeline_name}' has duplicate node id '{node.id}'")
        else:
            node_map[node.id] = node

    if not node_map:
        errors.append(f"Pipeline '{pipeline_name}' must contain at least one node")
        return errors

    if pipeline.entry not in node_map:
        errors.append(
            f"Pipeline '{pipeline_name}' entry node '{pipeline.entry}' does not exist in nodes"
        )

    for edge in pipeline.edges:
        if edge.source not in node_map:
            errors.append(
                f"Pipeline '{pipeline_name}' edge source '{edge.source}' does not exist in nodes"
            )
            continue
        if edge.target not in node_map:
            errors.append(
                f"Pipeline '{pipeline_name}' edge target '{edge.target}' does not exist in nodes"
            )
            continue
        if edge.source == edge.target:
            errors.append(
                f"Pipeline '{pipeline_name}' edge '{edge.source}' -> '{edge.target}' cannot be a self-loop"
            )
            continue

        if edge.when == "escalate":
            src_tier = get_node_tier(node_map[edge.source])
            dst_tier = get_node_tier(node_map[edge.target])
            if dst_tier <= src_tier:
                errors.append(
                    f"Pipeline '{pipeline_name}' escalate edge '{edge.source}' (tier {src_tier}) -> "
                    f"'{edge.target}' (tier {dst_tier}) must target a strictly higher tier"
                )

    errors.extend(_detect_non_escalate_cycle(pipeline_name, pipeline))
    return errors


def validate_graph(graph: GraphConfig | dict[str, Any]) -> GraphConfig:
    """Validate a GraphConfig or raw dict and return the validated GraphConfig.

    Raises GraphValidationError if any structural or safety check fails.
    """
    if isinstance(graph, dict):
        try:
            parsed = GraphConfig.model_validate(graph)
        except ValidationError as exc:
            raise GraphValidationError([str(exc)]) from exc
    else:
        parsed = graph

    errors: list[str] = []

    if parsed.defaults.max_hops < 1 or parsed.defaults.max_hops > MAX_HOPS_LIMIT:
        errors.append(
            f"defaults.max_hops={parsed.defaults.max_hops} must be between 1 and {MAX_HOPS_LIMIT}"
        )
    if (
        parsed.defaults.max_escalations < 0
        or parsed.defaults.max_escalations > MAX_ESCALATIONS_LIMIT
    ):
        errors.append(
            f"defaults.max_escalations={parsed.defaults.max_escalations} must be between 0 and {MAX_ESCALATIONS_LIMIT}"
        )
    if parsed.defaults.timeout_ms < 1 or parsed.defaults.timeout_ms > MAX_TIMEOUT_MS_LIMIT:
        errors.append(
            f"defaults.timeout_ms={parsed.defaults.timeout_ms} must be between 1 and {MAX_TIMEOUT_MS_LIMIT}"
        )
    if not (0.0 <= parsed.defaults.confidence_threshold <= 1.0):
        errors.append(
            f"defaults.confidence_threshold={parsed.defaults.confidence_threshold} must be between 0.0 and 1.0"
        )

    if not parsed.pipelines:
        errors.append("Graph must define at least one pipeline")

    for name, pipeline in parsed.pipelines.items():
        errors.extend(validate_pipeline(name, pipeline))

    if errors:
        raise GraphValidationError(errors)

    return parsed
