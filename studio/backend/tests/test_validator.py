"""Unit tests for NeuroRoute schema and graph validator."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from neuroroute.schema import GraphConfig
from neuroroute.validator import GraphValidationError, get_node_tier, validate_graph

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = REPO_ROOT / "neuroroute.graph.json"


def _load_canonical_dict() -> dict:
    return json.loads(GRAPH_PATH.read_text(encoding="utf-8"))


def test_canonical_graph_is_valid() -> None:
    raw = _load_canonical_dict()
    graph = validate_graph(raw)
    assert isinstance(graph, GraphConfig)
    assert graph.version == "1.0"
    assert graph.defaults.max_hops == 6
    assert graph.defaults.max_escalations == 2
    assert graph.defaults.timeout_ms == 10000
    assert graph.defaults.confidence_threshold == 0.75
    assert "auto" in graph.pipelines
    assert graph.pipelines["auto"].entry == "cache_1"


def test_cycle_on_non_escalate_edges_rejected() -> None:
    raw = _load_canonical_dict()
    # Add a cycle between ret_b -> llm_b -> ret_b on non-escalate edges
    raw["pipelines"]["auto"]["edges"].append(
        {"from": "llm_b", "to": "ret_b", "when": "always"}
    )
    with pytest.raises(GraphValidationError, match="cycle"):
        validate_graph(raw)


def test_self_loop_rejected() -> None:
    raw = _load_canonical_dict()
    raw["pipelines"]["auto"]["edges"].append(
        {"from": "llm_a", "to": "llm_a", "when": "always"}
    )
    with pytest.raises(GraphValidationError, match="self-loop"):
        validate_graph(raw)


def test_escalate_to_same_or_lower_tier_rejected() -> None:
    raw = _load_canonical_dict()
    # Replace valid gate_a -> llm_b escalation with invalid llm_b (tier 2) -> llm_a (tier 1)
    edges = [
        e for e in raw["pipelines"]["auto"]["edges"] if e["when"] != "escalate"
    ]
    edges.append({"from": "llm_b", "to": "llm_a", "when": "escalate"})
    raw["pipelines"]["auto"]["edges"] = edges

    with pytest.raises(GraphValidationError, match="strictly higher tier"):
        validate_graph(raw)


def test_escalate_to_same_tier_rejected() -> None:
    raw = _load_canonical_dict()
    edges = [
        e for e in raw["pipelines"]["auto"]["edges"] if e["when"] != "escalate"
    ]
    # gate_a (tier 1) -> llm_a (tier 1)
    edges.append({"from": "gate_a", "to": "llm_a", "when": "escalate"})
    raw["pipelines"]["auto"]["edges"] = edges

    with pytest.raises(GraphValidationError, match="strictly higher tier"):
        validate_graph(raw)


def test_escalate_to_higher_tier_allowed() -> None:
    raw = _load_canonical_dict()
    # Also add llm_b (tier 2) -> llm_c (tier 3) escalation
    raw["pipelines"]["auto"]["edges"].append(
        {"from": "llm_b", "to": "llm_c", "when": "escalate"}
    )
    graph = validate_graph(raw)
    nodes = {n.id: n for n in graph.pipelines["auto"].nodes}
    assert get_node_tier(nodes["gate_a"]) < get_node_tier(nodes["llm_b"])
    assert get_node_tier(nodes["llm_b"]) < get_node_tier(nodes["llm_c"])


def test_max_hops_exceeding_limit_rejected() -> None:
    raw = _load_canonical_dict()
    raw["defaults"]["max_hops"] = 7
    with pytest.raises(GraphValidationError, match="max_hops"):
        validate_graph(raw)


def test_max_hops_zero_rejected() -> None:
    raw = _load_canonical_dict()
    raw["defaults"]["max_hops"] = 0
    with pytest.raises(GraphValidationError, match="max_hops"):
        validate_graph(raw)


def test_max_escalations_exceeding_limit_rejected() -> None:
    raw = _load_canonical_dict()
    raw["defaults"]["max_escalations"] = 3
    with pytest.raises(GraphValidationError, match="max_escalations"):
        validate_graph(raw)


def test_timeout_ms_exceeding_limit_rejected() -> None:
    raw = _load_canonical_dict()
    raw["defaults"]["timeout_ms"] = 10001
    with pytest.raises(GraphValidationError, match="timeout_ms"):
        validate_graph(raw)


def test_missing_entry_node_rejected() -> None:
    raw = _load_canonical_dict()
    raw["pipelines"]["auto"]["entry"] = "nonexistent"
    with pytest.raises(GraphValidationError, match="entry node"):
        validate_graph(raw)


def test_unknown_edge_endpoint_rejected() -> None:
    raw = copy.deepcopy(_load_canonical_dict())
    raw["pipelines"]["auto"]["edges"].append(
        {"from": "llm_a", "to": "ghost_node", "when": "always"}
    )
    with pytest.raises(GraphValidationError, match="does not exist"):
        validate_graph(raw)
