"""FastAPI middleware server for NeuroRoute with local auth, SSE, and OpenAI proxy."""

from __future__ import annotations

import json
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from neuroroute.engine import GraphExecutor
from neuroroute.scanner import scan_directory
from neuroroute.schema import ChatCompletionRequest, RouteRequest, RouteResponse
from neuroroute.validator import GraphValidationError, validate_graph

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _ENV_PATH in (_REPO_ROOT / ".env", _REPO_ROOT.parent / ".env"):
    if _ENV_PATH.exists():
        for _line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

_DEFAULT_CONFIG_PATH = Path.home() / ".neuroroute" / "config.json"


class SimulateRequest(BaseModel):
    """Policy threshold simulation payload (zero LLM calls)."""

    reasoning_depth_b: float = Field(default=0.40, ge=0.0, le=1.0)
    needs_retrieval_b: float = Field(default=0.50, ge=0.0, le=1.0)
    needs_tool_c: float = Field(default=0.50, ge=0.0, le=1.0)
    domain_risk_c: float = Field(default=0.60, ge=0.0, le=1.0)
    confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)


def _load_benchmark_tier0_features() -> list[dict[str, float]]:
    """Compute real Tier 0 feature vectors from benchmark_50.jsonl when traces.db is sparse."""
    bench_root = _REPO_ROOT.parent / "benchmark"
    if not bench_root.exists():
        bench_root = _REPO_ROOT.parents[1] / "neuroroute-benchmark"
    bench_path = bench_root / "data" / "benchmark_50.jsonl"
    if not bench_path.exists():
        return []
    from neuroroute.tier0 import classify_query

    features: list[dict[str, float]] = []
    for line in bench_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        vec = classify_query(str(row.get("query", "")))
        features.append(
            {
                "reasoning_depth": float(vec.reasoning_depth),
                "needs_retrieval": float(vec.needs_retrieval),
                "needs_tool": float(vec.needs_tool),
                "domain_risk": float(vec.domain_risk),
                "confidence": float(vec.confidence),
            }
        )
    return features


def get_or_create_local_token(config_path: Path | str | None = None) -> str:
    """Load or generate a local nr_local_... bearer token in ~/.neuroroute/config.json."""
    env_token = os.environ.get("NEUROROUTE_API_TOKEN")
    if env_token and env_token.startswith("nr_local_"):
        return env_token

    path = Path(config_path or os.environ.get("NEUROROUTE_CONFIG_PATH") or _DEFAULT_CONFIG_PATH)
    data: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            data = {}

    token = data.get("token")
    if isinstance(token, str) and token.startswith("nr_local_"):
        return token

    token = f"nr_local_{secrets.token_hex(24)}"
    data["token"] = token
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return token


def require_local_auth(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
) -> str:
    """Enforce local bearer token auth (nr_local_...) on protected endpoints."""
    expected = get_or_create_local_token()
    presented: Optional[str] = None

    if authorization:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            presented = parts[1].strip()
    elif token and request.url.path == "/route/stream":
        # Allow ?token=... for browser EventSource SSE connections.
        presented = token.strip()

    if (
        not presented
        or not presented.startswith("nr_local_")
        or not secrets.compare_digest(presented, expected)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing local bearer token (nr_local_...)",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return presented


def resolve_pipeline_name(
    model: str,
    header_pipeline: Optional[str],
    available_pipelines: dict[str, Any],
) -> str:
    """Disambiguate pipeline via x-neuroroute-pipeline header or model='neuroroute/<name>'."""
    if header_pipeline and header_pipeline.strip():
        candidate = header_pipeline.strip()
    elif model.startswith("neuroroute/"):
        candidate = model.split("/", 1)[1].strip() or "auto"
    else:
        candidate = "auto"

    if candidate not in available_pipelines:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown pipeline '{candidate}'. Available: {sorted(available_pipelines.keys())}",
        )
    return candidate


_EXECUTOR: Optional[GraphExecutor] = None


def get_executor() -> GraphExecutor:
    """Return the singleton GraphExecutor instance."""
    global _EXECUTOR
    if _EXECUTOR is None:
        _EXECUTOR = GraphExecutor()
    return _EXECUTOR


def create_app() -> FastAPI:
    """Create and configure the NeuroRoute FastAPI application."""
    application = FastAPI(
        title="NeuroRoute",
        description="Privacy-First Visual AI Routing Middleware & SDK",
        version="0.1.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:4000",
            "http://localhost:4000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "x-neuroroute-pipeline"],
    )

    @application.get("/health")
    async def health() -> dict[str, Any]:
        executor = get_executor()
        return {
            "status": "ok",
            "version": executor.graph.version,
            "pipelines": sorted(executor.graph.pipelines.keys()),
        }

    @application.get("/scan")
    async def scan(
        path: Optional[str] = Query(default=None),
        _auth: str = Depends(require_local_auth),
    ) -> dict[str, Any]:
        target = Path(path).resolve() if path else _REPO_ROOT
        if not target.exists() or not target.is_dir():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid scan directory: {target}",
            )
        return scan_directory(target)

    @application.get("/graph")
    async def get_graph(
        _auth: str = Depends(require_local_auth),
    ) -> dict[str, Any]:
        executor = get_executor()
        return executor.graph.model_dump(by_alias=True)

    @application.post("/graph")
    async def update_graph(
        payload: dict[str, Any],
        _auth: str = Depends(require_local_auth),
    ) -> dict[str, Any]:
        try:
            validated = validate_graph(payload)
        except GraphValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"errors": exc.errors},
            ) from exc

        executor = get_executor()
        target_path = executor.graph_path or (_REPO_ROOT / "neuroroute.graph.json")
        target_path.write_text(
            json.dumps(validated.model_dump(by_alias=True), indent=2) + "\n",
            encoding="utf-8",
        )
        executor.reload(validated)
        return {
            "status": "ok",
            "path": str(target_path),
            "graph": validated.model_dump(by_alias=True),
        }

    @application.get("/traces")
    async def list_traces(
        limit: int = Query(default=50, ge=1, le=500),
        _auth: str = Depends(require_local_auth),
    ) -> dict[str, Any]:
        executor = get_executor()
        local_traces = [t.model_dump() for t in executor.trace_store.list_traces(limit=limit)]

        remote_url = os.environ.get("NEUROROUTE_REMOTE_TRACES_URL", "").strip()
        if not remote_url:
            return {
                "count": len(local_traces),
                "traces": local_traces,
            }

        merged: dict[str, dict[str, Any]] = {
            str(t.get("trace_id")): t for t in local_traces if t.get("trace_id")
        }
        try:
            import httpx

            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(remote_url, params={"limit": limit})
                if resp.status_code == 200:
                    payload = resp.json()
                    for item in payload.get("traces", []):
                        tid = str(item.get("trace_id") or "")
                        if tid and tid not in merged:
                            merged[tid] = item
        except Exception:
            pass

        combined = sorted(
            merged.values(),
            key=lambda t: str(t.get("created_at") or ""),
            reverse=True,
        )[:limit]
        return {
            "count": len(combined),
            "traces": combined,
        }

    @application.post("/simulate")
    async def simulate_policy(
        req: SimulateRequest,
        _auth: str = Depends(require_local_auth),
    ) -> dict[str, Any]:
        executor = get_executor()
        stored = [
            t.tier0.model_dump()
            for t in executor.trace_store.list_traces(limit=200)
            if t.tier0 is not None
        ]
        dataset = stored if len(stored) >= 5 else _load_benchmark_tier0_features()
        source = "traces" if len(stored) >= 5 else "benchmark_50_tier0"

        auto_pipe = executor.graph.pipelines.get("auto")
        discovered_labels: list[str] = []
        if auto_pipe is not None:
            tier0_ids = {n.id for n in auto_pipe.nodes if n.type == "tier0_classifier"}
            for edge in auto_pipe.edges:
                if edge.source in tier0_ids and edge.when and edge.when != "always":
                    lbl = edge.when.removeprefix("path_").upper()
                    if lbl not in discovered_labels:
                        discovered_labels.append(lbl)
        if not discovered_labels:
            discovered_labels = ["A", "B", "C"]

        counts: dict[str, int] = {lbl: 0 for lbl in discovered_labels}
        escalated = 0
        latencies_ms: list[float] = []
        total_cost = 0.0
        baseline_cost = 0.0012 * len(dataset)

        for item in dataset:
            r_depth = float(item.get("reasoning_depth", 0.0))
            n_ret = float(item.get("needs_retrieval", 0.0))
            n_tool = float(item.get("needs_tool", 0.0))
            d_risk = float(item.get("domain_risk", 0.0))
            conf = float(item.get("confidence", 0.85))
            rec = str(item.get("recommended_path", "")).removeprefix("path_").upper()

            if rec and rec not in {"A", "B", "C"} and rec in counts:
                counts[rec] += 1
                total_cost += 0.00095
                latencies_ms.append(480.0)
            elif (n_tool >= req.needs_tool_c or d_risk >= req.domain_risk_c) and "C" in counts:
                counts["C"] += 1
                total_cost += 0.00135
                latencies_ms.append(620.0)
            elif (n_ret >= req.needs_retrieval_b or r_depth >= req.reasoning_depth_b) and "B" in counts:
                counts["B"] += 1
                total_cost += 0.00095
                latencies_ms.append(480.0)
            elif "A" in counts:
                if conf < req.confidence_threshold and "B" in counts:
                    escalated += 1
                    counts["B"] += 1
                    total_cost += 0.00110
                    latencies_ms.append(540.0)
                else:
                    counts["A"] += 1
                    total_cost += 0.00018
                    latencies_ms.append(165.0)
            else:
                first_lbl = discovered_labels[0]
                counts[first_lbl] += 1
                total_cost += 0.00095
                latencies_ms.append(480.0)

        n_total = max(1, len(dataset))
        latencies_sorted = sorted(latencies_ms)
        mid = len(latencies_sorted) // 2
        est_p50_ms = (
            latencies_sorted[mid]
            if len(latencies_sorted) % 2 == 1
            else (latencies_sorted[mid - 1] + latencies_sorted[mid]) / 2.0
        )
        est_cost_saved_pct = round(
            max(0.0, (1.0 - (total_cost / max(1e-9, baseline_cost))) * 100.0),
            2,
        )

        dynamic_mix: dict[str, Any] = {
            lbl: round((cnt / n_total) * 100.0, 1) for lbl, cnt in counts.items()
        }
        dynamic_mix["counts"] = counts

        return {
            "source": source,
            "sample_size": len(dataset),
            "graph_paths": discovered_labels,
            "thresholds": req.model_dump(),
            "path_mix": dynamic_mix,
            "escalation_rate_pct": round((escalated / n_total) * 100.0, 1),
            "est_cost_saved_pct": est_cost_saved_pct,
            "est_p50_ms": round(est_p50_ms, 1),
        }

    @application.get("/benchmark/results")
    async def get_benchmark_results(
        _auth: str = Depends(require_local_auth),
    ) -> dict[str, Any]:
        bench_dir = _REPO_ROOT.parent / "benchmark"
        if not bench_dir.exists():
            bench_dir = _REPO_ROOT.parents[1] / "neuroroute-benchmark"
        summary_path = bench_dir / "results" / "summary.json"
        csv_path = bench_dir / "results" / "benchmark_latest.csv"
        if summary_path.exists():
            try:
                data = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if csv_path.exists():
                        import csv as _csv

                        with csv_path.open("r", encoding="utf-8", newline="") as cf:
                            all_csv = list(_csv.DictReader(cf))
                            rows = [r for r in all_csv if r.get("system") == "neuroroute"]
                        data["rows"] = rows
                        data["all_rows"] = all_csv
                    return data
            except (OSError, ValueError):
                pass

        return {
            "status": "missing",
            "total_queries": 0,
            "systems": {},
            "rows": [],
        }

    @application.post("/route", response_model=RouteResponse)
    async def route_query(
        req: RouteRequest,
        _auth: str = Depends(require_local_auth),
    ) -> RouteResponse:
        executor = get_executor()
        if req.pipeline != "dynamic" and req.pipeline not in executor.graph.pipelines:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown pipeline '{req.pipeline}'",
            )
        return await executor.run(
            query=req.query,
            pipeline_name=req.pipeline,
            context=req.context,
        )

    @application.get("/route/stream")
    async def route_stream(
        q: str = Query(..., min_length=1),
        pipeline: str = Query(default="auto"),
        _auth: str = Depends(require_local_auth),
    ) -> StreamingResponse:
        executor = get_executor()
        if pipeline != "dynamic" and pipeline not in executor.graph.pipelines:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown pipeline '{pipeline}'",
            )

        async def event_generator():
            async for event_type, data in executor.stream_route(query=q, pipeline_name=pipeline):
                yield f"event: {event_type}\ndata: {json.dumps(data)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        req: ChatCompletionRequest,
        x_neuroroute_pipeline: Optional[str] = Header(default=None, alias="x-neuroroute-pipeline"),
        _auth: str = Depends(require_local_auth),
    ) -> dict[str, Any] | StreamingResponse:
        executor = get_executor()
        pipeline_name = resolve_pipeline_name(
            model=req.model,
            header_pipeline=x_neuroroute_pipeline,
            available_pipelines=executor.graph.pipelines,
        )

        user_messages = [m.content for m in req.messages if m.role == "user"]
        query = user_messages[-1] if user_messages else req.messages[-1].content
        system_messages = [m.content for m in req.messages if m.role == "system"]
        context = {"system": "\n".join(system_messages)} if system_messages else None

        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if req.stream:
            async def openai_stream():
                result = await executor.run(
                    query=query,
                    pipeline_name=pipeline_name,
                    context=context,
                )
                used_model = result.model or f"neuroroute/{pipeline_name}"
                first_chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": used_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant"},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(first_chunk)}\n\n"

                content_chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": used_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": result.answer},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(content_chunk)}\n\n"

                done_chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": used_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop",
                        }
                    ],
                    "neuroroute": {
                        "trace_id": result.trace_id,
                        "pipeline": result.pipeline,
                        "path_taken": result.path_taken,
                        "confidence": result.confidence,
                        "escalations": result.escalations,
                        "total_cost_usd": result.total_cost_usd,
                        "wasted_cost_usd": result.wasted_cost_usd,
                        "total_latency_ms": result.total_latency_ms,
                    },
                }
                yield f"data: {json.dumps(done_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                openai_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        result = await executor.run(
            query=query,
            pipeline_name=pipeline_name,
            context=context,
        )

        total_in = sum(s.tokens_in for s in result.steps)
        total_out = sum(s.tokens_out for s in result.steps)

        return {
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created,
            "model": result.model or f"neuroroute/{pipeline_name}",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": result.answer,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": total_in,
                "completion_tokens": total_out,
                "total_tokens": total_in + total_out,
            },
            "neuroroute": {
                "trace_id": result.trace_id,
                "pipeline": result.pipeline,
                "path_taken": result.path_taken,
                "confidence": result.confidence,
                "escalations": result.escalations,
                "total_cost_usd": result.total_cost_usd,
                "wasted_cost_usd": result.wasted_cost_usd,
                "total_latency_ms": result.total_latency_ms,
            },
        }

    bench_site_dir = _REPO_ROOT.parent / "benchmark"
    if not bench_site_dir.exists():
        bench_site_dir = _REPO_ROOT.parents[1] / "neuroroute-benchmark"
    if bench_site_dir.exists() and bench_site_dir.is_dir():
        application.mount(
            "/benchmark-report",
            StaticFiles(directory=str(bench_site_dir), html=True),
            name="benchmark_report",
        )

    env_static = os.environ.get("NEUROROUTE_STATIC_DIR")
    repo_dist = _REPO_ROOT / "frontend" / "dist"
    pkg_static = Path(__file__).resolve().parent / "static"
    dist_dir = Path(env_static) if env_static else (repo_dist if repo_dist.exists() else pkg_static)
    if dist_dir.exists() and dist_dir.is_dir():
        application.mount(
            "/",
            StaticFiles(directory=str(dist_dir), html=True),
            name="studio_ui",
        )

    return application


app = create_app()
