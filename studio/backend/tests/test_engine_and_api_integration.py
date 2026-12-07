"""White-box integration tests for engine.py and main.py."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

import app.main as main_mod
from neuroroute.engine import GraphExecutor
from neuroroute.nodes.cache import ResponseCache
from neuroroute.schema import GraphConfig
from neuroroute.telemetry import TraceStore

_REPO_GRAPH = Path(__file__).resolve().parents[2] / "neuroroute.graph.json"


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_type = ""
        data_str = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_type = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                data_str = line[len("data: ") :].strip()
        if ev_type:
            events.append((ev_type, json.loads(data_str) if data_str else {}))
    return events


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate config token, graph file, trace DB, and cache per test."""
    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "traces.db"
    graph_path = tmp_path / "neuroroute.graph.json"
    shutil.copy2(_REPO_GRAPH, graph_path)
    g_raw = json.loads(graph_path.read_text(encoding="utf-8"))
    for n in g_raw["pipelines"]["auto"]["nodes"]:
        if n["id"] == "llm_a":
            n["config"]["samples"] = 3
    graph_path.write_text(json.dumps(g_raw), encoding="utf-8")

    monkeypatch.setenv("NEUROROUTE_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("NEUROROUTE_TRACES_DB", str(db_path))
    monkeypatch.setenv("NEUROROUTE_GRAPH_PATH", str(graph_path))
    monkeypatch.delenv("NEUROROUTE_API_TOKEN", raising=False)

    cache = ResponseCache()
    store = TraceStore(db_path=db_path)
    executor = GraphExecutor(graph=graph_path, cache=cache, trace_store=store)
    monkeypatch.setattr(main_mod, "_EXECUTOR", executor)

    token = main_mod.get_or_create_local_token(cfg_path)
    return {
        "token": token,
        "headers": {"Authorization": f"Bearer {token}"},
        "executor": executor,
        "graph_path": graph_path,
        "store": store,
        "cache": cache,
    }


def _mock_provider_factory(low_conf_keyword: str = "uncertain"):
    counter = {"n": 0}

    async def _fake_call_provider(
        provider: str,
        prompt: str,
        system: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        if provider == "gemini":
            return {
                "text": '{"verdict": "PASS", "confidence": 0.95, "reason": "Verified"}',
                "tokens_in": 45,
                "tokens_out": 18,
                "model": model or "gemini-2.0-flash",
                "raw_usage": {},
            }
        if "8b" in (model or "") or "20b" in (model or ""):
            if low_conf_keyword in prompt.lower():
                counter["n"] += 1
                return {
                    "text": f"Maybe answer {counter['n']}, I am not sure.",
                    "tokens_in": 40,
                    "tokens_out": 20,
                    "model": model or "llama-3.1-8b-instant",
                    "raw_usage": {},
                }
            return {
                "text": "Paris is the capital of France.",
                "tokens_in": 20,
                "tokens_out": 10,
                "model": model or "llama-3.1-8b-instant",
                "raw_usage": {},
            }
        return {
            "text": "Escalated authoritative answer from 70B model.",
            "tokens_in": 80,
            "tokens_out": 30,
            "model": model or "llama-3.3-70b-versatile",
            "raw_usage": {},
        }

    return _fake_call_provider


def test_auth_enforcement_and_strict_cors(isolated_env) -> None:
    headers = isolated_env["headers"]

    async def _run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main_mod.app),
            base_url="http://test",
        ) as client:
            r_health = await client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

            r_no_auth = await client.get("/scan")
            assert r_no_auth.status_code == 401

            r_bad_auth = await client.get(
                "/scan", headers={"Authorization": "Bearer invalid_token"}
            )
            assert r_bad_auth.status_code == 401

            r_ok_auth = await client.get("/scan", headers=headers)
            assert r_ok_auth.status_code == 200

            r_cors_ok = await client.options(
                "/route",
                headers={
                    "Origin": "http://127.0.0.1:4000",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert (
                r_cors_ok.headers.get("access-control-allow-origin")
                == "http://127.0.0.1:4000"
            )

            r_cors_bad = await client.options(
                "/route",
                headers={
                    "Origin": "http://evil.example.com",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert "access-control-allow-origin" not in r_cors_bad.headers

    asyncio.run(_run())


def test_chat_completions_pipeline_disambiguation(isolated_env) -> None:
    headers = isolated_env["headers"]
    executor: GraphExecutor = isolated_env["executor"]

    # Add a second pipeline 'fast' to verify disambiguation
    raw = json.loads(isolated_env["graph_path"].read_text(encoding="utf-8"))
    raw["pipelines"]["fast"] = raw["pipelines"]["auto"]
    executor.reload(GraphConfig.model_validate(raw))

    fake_provider = _mock_provider_factory()

    async def _run() -> None:
        with patch("neuroroute.nodes.llm.call_provider", side_effect=fake_provider), patch(
            "neuroroute.nodes.verify.call_provider", side_effect=fake_provider
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main_mod.app),
                base_url="http://test",
            ) as client:
                r_model = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "neuroroute/auto",
                        "messages": [{"role": "user", "content": "What is the capital of France?"}],
                    },
                    headers=headers,
                )
                assert r_model.status_code == 200
                body_a = r_model.json()
                assert body_a["object"] == "chat.completion"
                assert body_a["neuroroute"]["pipeline"] == "auto"

                r_hdr = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "neuroroute/auto",
                        "messages": [{"role": "user", "content": "Define HTTP"}],
                    },
                    headers={**headers, "x-neuroroute-pipeline": "fast"},
                )
                assert r_hdr.status_code == 200
                assert r_hdr.json()["neuroroute"]["pipeline"] == "fast"

                r_unknown = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "neuroroute/nonexistent",
                        "messages": [{"role": "user", "content": "Hi"}],
                    },
                    headers=headers,
                )
                assert r_unknown.status_code == 400

    asyncio.run(_run())


def test_escalation_a_to_c_with_wasted_cost(isolated_env) -> None:
    headers = isolated_env["headers"]
    executor: GraphExecutor = isolated_env["executor"]

    # Configure gate_a -> llm_c on escalate to test A -> C escalation + wasted cost
    raw = json.loads(isolated_env["graph_path"].read_text(encoding="utf-8"))
    for edge in raw["pipelines"]["auto"]["edges"]:
        if edge["from"] == "gate_a" and edge["when"] == "escalate":
            edge["to"] = "llm_c"
    executor.reload(GraphConfig.model_validate(raw))

    fake_provider = _mock_provider_factory("uncertain")

    async def _run() -> None:
        with patch("neuroroute.nodes.llm.call_provider", side_effect=fake_provider), patch(
            "neuroroute.nodes.verify.call_provider", side_effect=fake_provider
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main_mod.app),
                base_url="http://test",
            ) as client:
                r = await client.post(
                    "/route",
                    json={"query": "An uncertain trivia question"},
                    headers=headers,
                )
                assert r.status_code == 200
                data = r.json()
                assert data["escalations"] == 1
                assert data["path_taken"] == "C"
                assert data["wasted_cost_usd"] > 0.0
                assert any(s["wasted"] and s["status"] == "escalated" for s in data["steps"])

    asyncio.run(_run())


def test_max_hops_and_max_escalations_caps(isolated_env) -> None:
    # Build a graph with max_hops=2 and max_escalations=1
    graph_dict = {
        "version": "1.0",
        "defaults": {
            "max_hops": 2,
            "max_escalations": 1,
            "timeout_ms": 5000,
            "confidence_threshold": 0.90,
        },
        "pipelines": {
            "capped": {
                "entry": "llm_a",
                "nodes": [
                    {"id": "llm_a", "type": "llm", "config": {"provider": "groq", "model": "llama-3.1-8b-instant", "samples": 3}},
                    {"id": "gate_a", "type": "confidence_gate", "config": {"threshold": 0.99}},
                    {"id": "llm_b", "type": "llm", "config": {"provider": "groq", "model": "llama-3.3-70b-versatile", "samples": 1}},
                    {"id": "gate_b", "type": "confidence_gate", "config": {"threshold": 0.99}},
                    {"id": "llm_c", "type": "llm", "config": {"provider": "groq", "model": "llama-3.3-70b-versatile", "samples": 1}},
                ],
                "edges": [
                    {"from": "llm_a", "to": "gate_a", "when": "always"},
                    {"from": "gate_a", "to": "llm_b", "when": "escalate"},
                    {"from": "llm_b", "to": "gate_b", "when": "always"},
                    {"from": "gate_b", "to": "llm_c", "when": "escalate"},
                ],
            }
        },
    }
    fake_provider = _mock_provider_factory("uncertain")

    async def _run() -> None:
        with patch("neuroroute.nodes.llm.call_provider", side_effect=fake_provider):
            # 1) max_hops=2 stops after 2 nodes (llm_a, gate_a)
            ex_hops = GraphExecutor(
                graph=GraphConfig.model_validate(graph_dict),
                cache=ResponseCache(),
                trace_store=isolated_env["store"],
            )
            res_hops = await ex_hops.run("uncertain query", pipeline_name="capped")
            assert len(res_hops.steps) == 2

            # 2) max_hops=6, max_escalations=1 stops after 1 escalation (does not reach llm_c)
            graph_dict["defaults"]["max_hops"] = 6
            ex_esc = GraphExecutor(
                graph=GraphConfig.model_validate(graph_dict),
                cache=ResponseCache(),
                trace_store=isolated_env["store"],
            )
            res_esc = await ex_esc.run("uncertain query", pipeline_name="capped")
            assert res_esc.escalations == 1
            assert [s.node_id for s in res_esc.steps] == ["llm_a", "gate_a", "llm_b", "gate_b"]

    asyncio.run(_run())


def test_sse_route_stream_event_order(isolated_env) -> None:
    headers = isolated_env["headers"]
    fake_provider = _mock_provider_factory("uncertain")

    async def _run() -> None:
        with patch("neuroroute.nodes.llm.call_provider", side_effect=fake_provider), patch(
            "neuroroute.nodes.verify.call_provider", side_effect=fake_provider
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main_mod.app),
                base_url="http://test",
            ) as client:
                async with client.stream(
                    "GET",
                    "/route/stream?q=An%20uncertain%20question",
                    headers=headers,
                ) as resp:
                    assert resp.status_code == 200
                    body = (await resp.aread()).decode("utf-8")

        events = _parse_sse_events(body)
        types = [ev_type for ev_type, _ in events]
        assert "tier0" in types
        assert "node_start" in types
        assert "node_end" in types
        assert "escalation" in types
        assert types[-1] == "final"
        assert types.index("tier0") < types.index("escalation") < types.index("final")

    asyncio.run(_run())


def test_post_graph_rejects_cycles_and_get_scan(isolated_env) -> None:
    headers = isolated_env["headers"]

    cyclic_graph = {
        "version": "1.0",
        "defaults": {
            "max_hops": 6,
            "max_escalations": 2,
            "timeout_ms": 10000,
            "confidence_threshold": 0.75,
        },
        "pipelines": {
            "bad": {
                "entry": "n1",
                "nodes": [
                    {"id": "n1", "type": "cache", "config": {}},
                    {"id": "n2", "type": "guardrail", "config": {}},
                ],
                "edges": [
                    {"from": "n1", "to": "n2", "when": "miss"},
                    {"from": "n2", "to": "n1", "when": "pass"},
                ],
            }
        },
    }

    async def _run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main_mod.app),
            base_url="http://test",
        ) as client:
            r_bad = await client.post("/graph", json=cyclic_graph, headers=headers)
            assert r_bad.status_code == 422
            assert "cycle" in json.dumps(r_bad.json()).lower()

            r_scan = await client.get("/scan", headers=headers)
            assert r_scan.status_code == 200
            scan_data = r_scan.json()
            assert "routes" in scan_data
            assert "ai_calls" in scan_data
            assert len(scan_data["nodes"]) > 0
            assert len(scan_data["edges"]) > 0

    asyncio.run(_run())


def test_phase3_graph_traces_simulate_and_benchmark(isolated_env) -> None:
    headers = isolated_env["headers"]
    fake_provider = _mock_provider_factory()

    async def _run() -> None:
        with patch("neuroroute.nodes.llm.call_provider", side_effect=fake_provider), patch(
            "neuroroute.nodes.verify.call_provider", side_effect=fake_provider
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main_mod.app),
                base_url="http://test",
            ) as client:
                # CORS for Vite dev server origin
                r_vite = await client.options(
                    "/graph",
                    headers={
                        "Origin": "http://localhost:5173",
                        "Access-Control-Request-Method": "GET",
                    },
                )
                assert r_vite.headers.get("access-control-allow-origin") == "http://localhost:5173"

                # GET /graph
                r_graph = await client.get("/graph", headers=headers)
                assert r_graph.status_code == 200
                assert "auto" in r_graph.json()["pipelines"]

                # Execute one route so SQLite has a trace
                r_route = await client.post(
                    "/route",
                    json={"query": "What is the capital of France?"},
                    headers=headers,
                )
                assert r_route.status_code == 200

                # GET /traces
                r_traces = await client.get("/traces?limit=10", headers=headers)
                assert r_traces.status_code == 200
                assert r_traces.json()["count"] >= 1

                # POST /simulate (0 LLM calls)
                r_sim = await client.post(
                    "/simulate",
                    json={
                        "reasoning_depth_b": 0.40,
                        "needs_retrieval_b": 0.50,
                        "needs_tool_c": 0.50,
                        "domain_risk_c": 0.60,
                        "confidence_threshold": 0.75,
                    },
                    headers=headers,
                )
                assert r_sim.status_code == 200
                sim = r_sim.json()
                assert "path_mix" in sim
                assert "est_cost_saved_pct" in sim
                assert "est_p50_ms" in sim

                # GET /benchmark/results
                r_bench = await client.get("/benchmark/results", headers=headers)
                assert r_bench.status_code == 200
                bench = r_bench.json()
                assert "systems" in bench

    asyncio.run(_run())
