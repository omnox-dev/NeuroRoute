"""In-process Python SDK for executing NeuroRoute pipelines without a sidecar."""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
from pathlib import Path
from typing import Any, Optional

from app.engine import GraphExecutor
from app.schema import RouteResponse, Tier0Vector
from app.telemetry import TraceStore
from app.tier0 import DEFAULT_WEIGHTS_PATH, Tier0Classifier

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_existing_path(candidate: str | Path, fallback: Path) -> Path:
    p = Path(candidate)
    if p.exists():
        return p.resolve()
    repo_candidate = _REPO_ROOT / candidate
    if repo_candidate.exists():
        return repo_candidate.resolve()
    return fallback.resolve()


class NeuroRoute:
    """In-process NeuroRoute DAG router reading neuroroute.graph.json & tier0_weights.json."""

    def __init__(
        self,
        graph_path: str | Path = "neuroroute.graph.json",
        weights_path: str | Path | None = None,
        prices_path: str | Path | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        if prices_path is not None:
            os.environ["NEUROROUTE_PRICES_PATH"] = str(Path(prices_path).resolve())

        resolved_graph = _resolve_existing_path(
            graph_path,
            _REPO_ROOT / "neuroroute.graph.json",
        )
        resolved_weights = (
            _resolve_existing_path(weights_path, DEFAULT_WEIGHTS_PATH)
            if weights_path is not None
            else DEFAULT_WEIGHTS_PATH
        )

        classifier = Tier0Classifier(resolved_weights)
        trace_store = TraceStore(db_path=db_path) if db_path is not None else None
        self.graph_path = resolved_graph
        self.weights_path = resolved_weights
        self.executor = GraphExecutor(
            graph=resolved_graph,
            classifier=classifier,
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
