"""DAG graph execution engine with confidence gating, escalation, and SSE events."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from .nodes.cache import DEFAULT_CACHE, ResponseCache, run_cache
from .nodes.guardrail import run_guardrail
from .nodes.llm import run_llm
from .nodes.retrieve import DEFAULT_RETRIEVER, LocalBM25Retriever, run_retrieve
from .nodes.tools import run_tools
from .nodes.verify import run_verify
from .schema import (
    EdgeConfig,
    GraphConfig,
    NodeConfig,
    PipelineConfig,
    RouteResponse,
    Tier0Vector,
    TraceRecord,
    TraceStep,
    resolve_bundled_asset,
)
from .telemetry import DEFAULT_TRACE_STORE, TraceStore, reset_trace_context, trace_context, traced
from .tier0 import Tier0Classifier, get_classifier
from .validator import get_node_tier, validate_graph

_DEFAULT_GRAPH_PATH = resolve_bundled_asset(
    Path(__file__).resolve().parents[1] / "neuroroute.graph.json",
    "neuroroute.graph.json",
)

_HEDGING_RE = re.compile(
    r"\b(maybe|perhaps|possibly|probably|might|could be|uncertain|not sure|i think|approximately|roughly)\b",
    re.IGNORECASE,
)

EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


def compute_weighted_confidence(
    llm_confidence: float,
    tier0_confidence: float,
    answer: str,
    verifier_confidence: Optional[float] = None,
    verified: Optional[bool] = None,
) -> float:
    """Compute weighted confidence from LLM agreement, Tier 0 certainty, and hedging."""
    hedging_hits = len(_HEDGING_RE.findall(answer or ""))
    hedging_score = max(0.0, 1.0 - 0.2 * hedging_hits)

    base = 0.60 * float(llm_confidence) + 0.25 * float(tier0_confidence) + 0.15 * hedging_score
    if verifier_confidence is not None:
        base = 0.65 * base + 0.35 * float(verifier_confidence)
    if verified is False:
        base = min(base, 0.45)

    return round(max(0.0, min(1.0, base)), 4)


def _infer_path_label(node: NodeConfig) -> str:
    """Map a node to a short path label (A, B, C, or tier)."""
    nid = node.id.lower()
    if nid.endswith("_a"):
        return "A"
    if nid.endswith("_b"):
        return "B"
    if nid.endswith("_c"):
        return "C"
    tier = get_node_tier(node)
    if tier <= 1:
        return "A"
    if tier == 2:
        return "B"
    return "C"


class GraphExecutor:
    """Validates and executes NeuroRoute DAG pipelines with escalation & telemetry."""

    def __init__(
        self,
        graph: GraphConfig | Path | str | None = None,
        cache: ResponseCache | None = None,
        retriever: LocalBM25Retriever | None = None,
        trace_store: TraceStore | None = None,
        classifier: Tier0Classifier | None = None,
    ) -> None:
        self.cache = cache or DEFAULT_CACHE
        self.retriever = retriever or DEFAULT_RETRIEVER
        self.trace_store = trace_store or DEFAULT_TRACE_STORE
        self._classifier = classifier
        self.graph_path: Optional[Path] = None

        if isinstance(graph, GraphConfig):
            self.graph = validate_graph(graph)
        else:
            env_path = os.environ.get("NEUROROUTE_GRAPH_PATH")
            resolved = Path(graph or env_path or _DEFAULT_GRAPH_PATH)
            self.graph_path = resolved
            self.graph = self.load_graph(resolved)

    @staticmethod
    def load_graph(path: Path | str) -> GraphConfig:
        """Load and validate a neuroroute.graph.json file."""
        resolved = Path(path)
        with resolved.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return validate_graph(raw)

    def reload(self, graph: GraphConfig | Path | str | None = None) -> GraphConfig:
        """Reload and validate the graph configuration."""
        if isinstance(graph, GraphConfig):
            self.graph = validate_graph(graph)
        else:
            target = Path(graph) if graph is not None else (self.graph_path or _DEFAULT_GRAPH_PATH)
            self.graph_path = target
            self.graph = self.load_graph(target)
        return self.graph

    def _get_classifier(self) -> Tier0Classifier:
        if self._classifier is None:
            self._classifier = get_classifier()
        return self._classifier

    @staticmethod
    def _select_next_edge(
        edges: list[EdgeConfig],
        when_value: str,
    ) -> Optional[EdgeConfig]:
        for edge in edges:
            if edge.when == when_value:
                return edge
        for edge in edges:
            if edge.when == "always":
                return edge
        return None

    async def _emit(
        self,
        on_event: Optional[EventCallback],
        event_type: str,
        payload: dict[str, Any],
    ) -> None:
        if on_event is not None:
            await on_event(event_type, payload)

    async def _execute_node(
        self,
        node: NodeConfig,
        state: dict[str, Any],
        timeout_s: float,
        on_event: Any = None,
    ) -> dict[str, Any]:
        """Execute a single node wrapped with telemetry.traced()."""
        query = state["query"]

        @traced(node_id=node.id, node_type=node.type)
        async def _run() -> dict[str, Any]:
            if node.type == "cache":
                return await run_cache(query, config=node.config, cache=self.cache)
            if node.type == "guardrail":
                return await run_guardrail(query, config=node.config)
            if node.type == "tier0_classifier":
                vec = self._get_classifier().classify(query, config=node.config)
                return {
                    "tier0": vec,
                    "recommended_path": vec.recommended_path,
                    "confidence": vec.confidence,
                    "when": vec.recommended_path,
                }
            if node.type == "retrieve":
                return await run_retrieve(query, config=node.config, retriever=self.retriever)
            if node.type == "tool":
                return await run_tools(query, config=node.config)
            if node.type == "llm":
                from .providers.groq import token_callback_context

                cfg = dict(node.config)
                cfg.setdefault("timeout_s", timeout_s)
                samples = max(1, int(cfg.get("samples", 1)))

                async def _on_token(delta: str) -> None:
                    if on_event is not None:
                        await on_event("token", {"node_id": node.id, "delta": delta})

                cb = _on_token if (on_event is not None and samples == 1) else None
                with token_callback_context(cb):
                    return await run_llm(
                        query,
                        config=cfg,
                        context=state.get("context") or None,
                        tool_result=state.get("tool_result"),
                    )
            if node.type == "confidence_gate":
                threshold = float(
                    node.config.get("threshold", self.graph.defaults.confidence_threshold)
                )
                conf = float(state.get("confidence", 0.0))
                should_escalate = conf < threshold
                return {
                    "threshold": threshold,
                    "confidence": conf,
                    "escalate": should_escalate,
                    "when": "escalate" if should_escalate else "pass",
                }
            if node.type == "verifier":
                cfg = dict(node.config)
                cfg.setdefault("timeout_s", timeout_s)
                evidence_parts: list[str] = []
                if state.get("context"):
                    evidence_parts.append(str(state["context"]))
                if state.get("tool_result") is not None:
                    evidence_parts.append(f"Tool result: {state['tool_result']}")
                return await run_verify(
                    question=query,
                    answer=str(state.get("answer", "")),
                    evidence="\n\n".join(evidence_parts),
                    config=cfg,
                )
            raise ValueError(f"Unsupported node type: {node.type}")

        return await _run()

    async def run(
        self,
        query: str,
        pipeline_name: str = "auto",
        context: Optional[dict[str, Any]] = None,
        on_event: Optional[EventCallback] = None,
        persist: bool = True,
    ) -> RouteResponse:
        """Execute a pipeline DAG for the given query and return RouteResponse."""
        if pipeline_name == "dynamic" and "dynamic" not in self.graph.pipelines:
            base_key = "auto" if "auto" in self.graph.pipelines else next(iter(self.graph.pipelines))
            pipeline = self.graph.pipelines[base_key]
        elif pipeline_name not in self.graph.pipelines:
            raise ValueError(f"Unknown pipeline '{pipeline_name}'")
        else:
            pipeline = self.graph.pipelines[pipeline_name]
        node_map: dict[str, NodeConfig] = {n.id: n for n in pipeline.nodes}
        outgoing: dict[str, list[EdgeConfig]] = {}
        for edge in pipeline.edges:
            outgoing.setdefault(edge.source, []).append(edge)

        max_hops = self.graph.defaults.max_hops
        max_escalations = self.graph.defaults.max_escalations
        timeout_s = max(0.5, self.graph.defaults.timeout_ms / 1000.0)

        trace_id = f"nr_{uuid.uuid4().hex[:12]}"
        steps: list[TraceStep] = []
        token = trace_context(steps)
        t_start = time.perf_counter()

        extra_context = ""
        if context and isinstance(context, dict):
            extra_context = str(context.get("context", "") or "")

        state: dict[str, Any] = {
            "query": query,
            "context": extra_context,
            "tool_result": None,
            "answer": "",
            "final_model": None,
            "confidence": 0.0,
            "tier0": None,
            "path_taken": "",
            "escalations": 0,
            "wasted_cost_usd": 0.0,
            "status": "ok",
            "budget_tier": None,
            "budget_usd": None,
            "stop_reason": "completed",
            "last_llm_step_indices": [],
            "last_llm_node": None,
        }

        current_id: Optional[str] = pipeline.entry
        hops = 0

        try:
            while current_id is not None and hops < max_hops:
                node = node_map[current_id]
                if (
                    state["budget_usd"] is not None
                    and node.type in ("llm", "verifier")
                    and sum(s.cost_usd for s in steps) >= float(state["budget_usd"])
                ):
                    state["stop_reason"] = "budget_exhausted"
                    break
                hops += 1

                await self._emit(
                    on_event,
                    "node_start",
                    {
                        "trace_id": trace_id,
                        "node_id": node.id,
                        "node_type": node.type,
                        "hop": hops,
                    },
                )

                result = await self._execute_node(
                    node,
                    state,
                    timeout_s=timeout_s,
                    on_event=on_event,
                )
                step = steps[-1] if steps else None

                if node.type == "cache":
                    if result.get("hit"):
                        cached_val = result.get("value")
                        if isinstance(cached_val, dict):
                            state["answer"] = str(cached_val.get("answer", ""))
                            state["final_model"] = cached_val.get("model")
                            state["confidence"] = float(cached_val.get("confidence", 1.0))
                        else:
                            state["answer"] = str(cached_val or "")
                            state["confidence"] = 1.0
                        state["path_taken"] = "CACHE"
                        state["status"] = "cached"
                        if step:
                            step.status = "cached"
                        await self._emit(
                            on_event,
                            "node_end",
                            {
                                "trace_id": trace_id,
                                "node_id": node.id,
                                "node_type": node.type,
                                "status": "cached",
                                "latency_ms": step.latency_ms if step else 0.0,
                                "cost_usd": 0.0,
                            },
                        )
                        break

                elif node.type == "guardrail":
                    if result.get("blocked"):
                        reasons = ", ".join(result.get("reasons", [])) or "policy_violation"
                        state["answer"] = f"Request blocked by NeuroRoute guardrail ({reasons})."
                        state["path_taken"] = "BLOCKED"
                        state["status"] = "blocked"
                        state["confidence"] = 1.0
                        if step:
                            step.status = "blocked"
                        await self._emit(
                            on_event,
                            "node_end",
                            {
                                "trace_id": trace_id,
                                "node_id": node.id,
                                "node_type": node.type,
                                "status": "blocked",
                                "reasons": result.get("reasons", []),
                                "latency_ms": step.latency_ms if step else 0.0,
                                "cost_usd": 0.0,
                            },
                        )
                        break
                    if result.get("sanitized_query"):
                        state["query"] = result["sanitized_query"]

                elif node.type == "tier0_classifier":
                    tier0_vec: Tier0Vector = result["tier0"]
                    state["tier0"] = tier0_vec
                    state["path_taken"] = tier0_vec.recommended_path.replace("path_", "").upper()
                    await self._emit(
                        on_event,
                        "tier0",
                        {
                            "trace_id": trace_id,
                            **tier0_vec.model_dump(),
                        },
                    )
                    if pipeline_name == "dynamic":
                        from .composer import allocate_budget, compose_query_graph

                        budget = allocate_budget(tier0_vec)
                        state["budget_tier"] = budget["budget_tier"]
                        state["budget_usd"] = budget["budget_usd"]
                        dyn_pipe = compose_query_graph(tier0_vec, defaults=self.graph.defaults)
                        node_map = {n.id: n for n in dyn_pipe.nodes}
                        outgoing = {}
                        for edge in dyn_pipe.edges:
                            outgoing.setdefault(edge.source, []).append(edge)

                elif node.type == "retrieve":
                    retrieved_ctx = str(result.get("context", "") or "")
                    if retrieved_ctx:
                        state["context"] = (
                            f"{state['context']}\n\n{retrieved_ctx}".strip()
                            if state["context"]
                            else retrieved_ctx
                        )

                elif node.type == "tool":
                    if result.get("ok") and result.get("result") is not None:
                        state["tool_result"] = f"{result['expression']} = {result['result']}"

                elif node.type == "llm":
                    state["answer"] = str(result.get("answer", ""))
                    state["final_model"] = result.get("model")
                    state["path_taken"] = _infer_path_label(node)
                    tier0_conf = state["tier0"].confidence if state["tier0"] else 0.75
                    state["confidence"] = compute_weighted_confidence(
                        llm_confidence=float(result.get("confidence", 0.85)),
                        tier0_confidence=tier0_conf,
                        answer=state["answer"],
                    )
                    if steps:
                        state["last_llm_step_indices"].append(len(steps) - 1)
                    state["last_llm_node"] = node

                elif node.type == "verifier":
                    tier0_conf = state["tier0"].confidence if state["tier0"] else 0.75
                    state["confidence"] = compute_weighted_confidence(
                        llm_confidence=state["confidence"],
                        tier0_confidence=tier0_conf,
                        answer=state["answer"],
                        verifier_confidence=float(result.get("confidence", 0.8)),
                        verified=bool(result.get("verified", True)),
                    )

                await self._emit(
                    on_event,
                    "node_end",
                    {
                        "trace_id": trace_id,
                        "node_id": node.id,
                        "node_type": node.type,
                        "status": step.status if step else "ok",
                        "latency_ms": step.latency_ms if step else 0.0,
                        "tokens_in": step.tokens_in if step else 0,
                        "tokens_out": step.tokens_out if step else 0,
                        "cost_usd": step.cost_usd if step else 0.0,
                        "model": step.model if step else None,
                    },
                )

                # Determine next edge
                when_val = str(result.get("when", "always"))
                candidates = outgoing.get(node.id, [])
                next_edge = self._select_next_edge(candidates, when_val)

                # Enforce escalation cap and log wasted cost
                if next_edge is not None and next_edge.when == "escalate":
                    if state["escalations"] >= max_escalations:
                        next_edge = None
                    else:
                        state["escalations"] += 1
                        wasted_here = 0.0
                        for idx in state["last_llm_step_indices"]:
                            if not steps[idx].wasted:
                                steps[idx].wasted = True
                                steps[idx].status = "escalated"
                                wasted_here += steps[idx].cost_usd
                        state["wasted_cost_usd"] = round(
                            state["wasted_cost_usd"] + wasted_here, 8
                        )
                        from_path = (
                            _infer_path_label(state["last_llm_node"])
                            if state["last_llm_node"]
                            else state["path_taken"] or "A"
                        )
                        to_node = node_map[next_edge.target]
                        to_path = _infer_path_label(to_node)
                        await self._emit(
                            on_event,
                            "escalation",
                            {
                                "trace_id": trace_id,
                                "from": from_path,
                                "to": to_path,
                                "reason": (
                                    f"Confidence {state['confidence']:.2f} < "
                                    f"threshold {result.get('threshold', self.graph.defaults.confidence_threshold):.2f}"
                                ),
                                "confidence": state["confidence"],
                                "wasted_cost_usd": wasted_here,
                            },
                        )

                current_id = next_edge.target if next_edge is not None else None

            # Cache successful non-cached, non-blocked answers
            if state["status"] == "ok" and state["answer"] and pipeline.nodes[0].type == "cache":
                cache_mode = str(pipeline.nodes[0].config.get("mode", "exact_normalized"))
                self.cache.set(
                    query,
                    {
                        "answer": state["answer"],
                        "model": state["final_model"],
                        "confidence": state["confidence"],
                        "path_taken": state["path_taken"],
                    },
                    mode=cache_mode,
                )

            total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            total_tokens_in = sum(s.tokens_in for s in steps)
            total_tokens_out = sum(s.tokens_out for s in steps)
            total_cost_usd = round(sum(s.cost_usd for s in steps), 8)
            wasted_cost_usd = round(sum(s.cost_usd for s in steps if s.wasted), 8)

            if persist:
                record = TraceRecord(
                    trace_id=trace_id,
                    pipeline=pipeline_name,
                    query=query,
                    path_taken=state["path_taken"],
                    final_model=state["final_model"],
                    answer=state["answer"],
                    confidence=state["confidence"],
                    escalations=state["escalations"],
                    hops=hops,
                    total_tokens_in=total_tokens_in,
                    total_tokens_out=total_tokens_out,
                    total_cost_usd=total_cost_usd,
                    wasted_cost_usd=wasted_cost_usd,
                    total_latency_ms=total_latency_ms,
                    status=state["status"],
                    tier0=state["tier0"],
                    steps=steps,
                )
                self.trace_store.save_trace(record)

            response = RouteResponse(
                trace_id=trace_id,
                pipeline=pipeline_name,
                answer=state["answer"],
                model=state["final_model"],
                path_taken=state["path_taken"],
                confidence=state["confidence"],
                escalations=state["escalations"],
                total_cost_usd=total_cost_usd,
                wasted_cost_usd=wasted_cost_usd,
                total_tokens_in=total_tokens_in,
                total_tokens_out=total_tokens_out,
                total_latency_ms=total_latency_ms,
                budget_tier=state["budget_tier"],
                budget_usd=state["budget_usd"],
                stop_reason=state["stop_reason"] if pipeline_name == "dynamic" else None,
                tier0=state["tier0"],
                steps=steps,
            )

            await self._emit(on_event, "final", response.model_dump())
            return response
        finally:
            reset_trace_context(token)

    async def stream_route(
        self,
        query: str,
        pipeline_name: str = "auto",
        context: Optional[dict[str, Any]] = None,
    ):
        """Async generator yielding (event_type, payload) tuples for SSE streaming."""
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        async def _on_event(event_type: str, payload: dict[str, Any]) -> None:
            await queue.put((event_type, payload))

        async def _runner() -> None:
            try:
                await self.run(
                    query=query,
                    pipeline_name=pipeline_name,
                    context=context,
                    on_event=_on_event,
                )
            except Exception as exc:
                import logging
                logging.getLogger("neuroroute.engine").exception("stream_route failed: %s", exc)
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
            if not task.done():
                task.cancel()
