"""In-process Python SDK for executing NeuroRoute pipelines without a sidecar."""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import re
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

from .engine import GraphExecutor
from .nodes.retrieve import LocalBM25Retriever
from .scanner import scan_repo
from .schema import GraphConfig, RouteResponse, Tier0Vector, TraceRecord, resolve_bundled_asset
from .telemetry import TraceStore
from .tier0 import DEFAULT_WEIGHTS_PATH, Tier0Classifier

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv_file(env_file: Path) -> None:
    """Load key=value pairs from a .env file without overriding existing env vars."""
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


def _resolve_existing_path(candidate: str | Path, fallback: Path) -> Path:
    p = Path(candidate)
    if p.exists():
        return p.resolve()
    repo_candidate = _REPO_ROOT / candidate
    if repo_candidate.exists():
        return repo_candidate.resolve()
    return fallback.resolve()


@runtime_checkable
class BaseClassifier(Protocol):
    """Protocol for pluggable NeuroRoute classifiers."""

    def classify(self, query: str, config: Optional[dict[str, Any]] = None) -> Tier0Vector:
        ...


def _coerce_tier0(result: Any, latency_ms: float, path_map: dict[str, str] | None = None) -> Tier0Vector:
    if isinstance(result, Tier0Vector):
        return result
    if isinstance(result, dict):
        if "recommended_path" in result:
            return Tier0Vector(**result)
        raw = str(result.get("path") or result.get("model_name") or result.get("model") or "path_a")
    else:
        raw = str(result or "path_a")

    key = raw.strip().lower()
    if path_map and raw in path_map:
        path = path_map[raw]
    elif path_map and key in path_map:
        path = path_map[key]
    elif key in {"path_a", "a", "easy", "small"} or re.search(
        r"(?<!\d)(8b|20b)(?![a-z0-9])|\b(mini|lite|small)\b", key
    ):
        path = "path_a"
    elif key in {"path_c", "c", "hard", "tool", "reasoning"} or any(k in key for k in ("o1", "o3", "r1", "reason")):
        path = "path_c"
    elif key in {"path_b", "b", "moderate", "rag", "large"}:
        path = "path_b"
    else:
        path = "path_b"

    return Tier0Vector(
        reasoning_depth=0.15 if path == "path_a" else (0.55 if path == "path_b" else 0.85),
        needs_retrieval=0.75 if path == "path_b" else 0.0,
        needs_tool=0.75 if path == "path_c" else 0.0,
        domain_risk=0.0,
        recommended_path=path,
        confidence=0.85,
        latency_ms=round(latency_ms, 3),
    )


class _ExternalRouterAdapter:
    """Adapts a callable or LLMRouter-style (.route_single) router to BaseClassifier."""

    def __init__(self, router: Any, path_map: dict[str, str] | None = None) -> None:
        self._router = router
        self._path_map = path_map

    def classify(self, query: str, config: Optional[dict[str, Any]] = None) -> Tier0Vector:
        t0 = time.perf_counter()
        if hasattr(self._router, "route_single"):
            out = self._router.route_single({"query": query})
        elif callable(self._router):
            out = self._router(query)
        else:
            raise TypeError(
                "classifier must implement .classify(query), .route_single(data), or be callable"
            )
        return _coerce_tier0(out, (time.perf_counter() - t0) * 1000.0, self._path_map)


def adapt_classifier(classifier: Any, path_map: dict[str, str] | None = None) -> BaseClassifier:
    """Normalize a native classifier, callable, or LLMRouter MetaRouter to BaseClassifier."""
    if hasattr(classifier, "classify"):
        return classifier
    return _ExternalRouterAdapter(classifier, path_map=path_map)


class NeuroRoute:
    """In-process NeuroRoute DAG router reading neuroroute.graph.json & tier0_weights.json."""

    def __init__(
        self,
        graph_path: str | Path = "neuroroute.graph.json",
        weights_path: str | Path | None = None,
        prices_path: str | Path | None = None,
        db_path: str | Path | None = None,
        corpus_dir: str | Path | None = None,
        env_path: str | Path | None = None,
        classifier: BaseClassifier | Callable[[str], Any] | Any | None = None,
        path_map: dict[str, str] | None = None,
    ) -> None:
        if env_path is not None:
            _load_dotenv_file(Path(env_path))
        _load_dotenv_file(Path.cwd() / ".env")
        _load_dotenv_file(_REPO_ROOT / ".env")

        if prices_path is not None:
            os.environ["NEUROROUTE_PRICES_PATH"] = str(Path(prices_path).resolve())
        if corpus_dir is not None:
            os.environ["NEUROROUTE_CORPUS_DIR"] = str(Path(corpus_dir).resolve())

        resolved_graph = _resolve_existing_path(
            graph_path,
            resolve_bundled_asset(_REPO_ROOT / "neuroroute.graph.json", "neuroroute.graph.json"),
        )
        env_weights = os.environ.get("NEUROROUTE_WEIGHTS_PATH")
        effective_weights = weights_path if weights_path is not None else env_weights
        resolved_weights = (
            _resolve_existing_path(effective_weights, DEFAULT_WEIGHTS_PATH)
            if effective_weights is not None
            else DEFAULT_WEIGHTS_PATH
        )

        active_classifier = (
            adapt_classifier(classifier, path_map=path_map)
            if classifier is not None
            else Tier0Classifier(resolved_weights)
        )
        retriever = LocalBM25Retriever(corpus_dir) if corpus_dir is not None else None
        trace_store = TraceStore(db_path=db_path) if db_path is not None else None
        self.graph_path = resolved_graph
        self.weights_path = resolved_weights
        self.executor = GraphExecutor(
            graph=resolved_graph,
            retriever=retriever,
            classifier=active_classifier,
            trace_store=trace_store,
        )

    def classify(self, query: str) -> Tier0Vector:
        """Run local <15 ms Tier 0 classification without any LLM calls."""
        return self.executor._get_classifier().classify(query)

    async def arun(
        self,
        query: str,
        pipeline: str = "auto",
        context: Optional[dict[str, Any]] = None,
        persist: bool = True,
    ) -> RouteResponse:
        """Execute a routing pipeline asynchronously in-process."""
        return await self.executor.run(
            query=query,
            pipeline_name=pipeline,
            context=context,
            persist=persist,
        )

    def run(
        self,
        query: str,
        pipeline: str = "auto",
        context: Optional[dict[str, Any]] = None,
        persist: bool = True,
    ) -> RouteResponse:
        """Execute a routing pipeline synchronously in-process."""
        coro = self.arun(
            query=query,
            pipeline=pipeline,
            context=context,
            persist=persist,
        )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    async def astream(
        self,
        query: str,
        pipeline: str = "auto",
        context: Optional[dict[str, Any]] = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Stream (event_type, payload) routing events asynchronously in-process."""
        async for event in self.executor.stream_route(
            query=query,
            pipeline_name=pipeline,
            context=context,
        ):
            yield event

    @property
    def graph(self) -> GraphConfig:
        """Return the loaded GraphConfig."""
        return self.executor.graph

    def traces(self, limit: int = 50) -> list[TraceRecord]:
        """Return recent TraceRecord entries from the local SQLite TraceStore."""
        return self.executor.trace_store.list_traces(limit=limit)

    def get_trace(self, trace_id: str) -> Optional[TraceRecord]:
        """Fetch a single TraceRecord by trace_id."""
        return self.executor.trace_store.get_trace(trace_id)

    def scan(self, repo_path: str | Path = ".") -> dict[str, Any]:
        """Scan a repository for AI SDK calls, frameworks, and routing opportunities."""
        return scan_repo(Path(repo_path).resolve())
