"""White-box tests for Phase 4: NeuroRoute SDK, CLI, OpenAI SSE streaming, and 50-query benchmark."""

from __future__ import annotations

import asyncio
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app.main as main_mod
from neuroroute import NeuroRoute
from neuroroute.cli import build_parser


async def _mock_call_provider(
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
            "text": '{"verdict": "PASS", "confidence": 0.96, "reason": "Verified"}',
            "tokens_in": 30,
            "tokens_out": 12,
            "model": model or "gemini-2.0-flash",
            "raw_usage": {},
        }
    return {
        "text": "Paris is the capital of France.",
        "tokens_in": 20,
        "tokens_out": 10,
        "model": model or "llama-3.1-8b-instant",
        "raw_usage": {},
    }


def test_sdk_in_process_classify_and_run(tmp_path: Path) -> None:
    nr = NeuroRoute(
        graph_path=REPO_ROOT / "neuroroute.graph.json",
        db_path=tmp_path / "sdk_traces.db",
    )
    vec = nr.classify("What is the capital of France?")
    assert vec.recommended_path == "path_a"
    assert 0.0 <= vec.confidence <= 1.0

    with patch("neuroroute.nodes.llm.call_provider", side_effect=_mock_call_provider), patch(
        "neuroroute.nodes.verify.call_provider", side_effect=_mock_call_provider
    ):
        resp = nr.run("What is the capital of France?", pipeline="auto", persist=True)

    assert resp.pipeline == "auto"
    assert resp.answer == "Paris is the capital of France."
    assert resp.path_taken == "A"
    assert resp.total_cost_usd > 0.0


def test_cli_argument_parser_studio_and_serve() -> None:
    parser = build_parser()

    studio_args = parser.parse_args(
        ["studio", "--host", "127.0.0.1", "--port", "4000", "--no-browser"]
    )
    assert studio_args.command == "studio"
    assert studio_args.host == "127.0.0.1"
    assert studio_args.port == 4000
    assert studio_args.no_browser is True
    assert studio_args.graph == "neuroroute.graph.json"

    serve_args = parser.parse_args(["serve", "--port", "4100", "--graph", "custom.json"])
    assert serve_args.command == "serve"
    assert serve_args.host == "127.0.0.1"
    assert serve_args.port == 4100
    assert serve_args.graph == "custom.json"


def test_openai_chat_completions_stream_true(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "traces.db"
    monkeypatch.setenv("NEUROROUTE_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("NEUROROUTE_TRACES_DB", str(db_path))
    monkeypatch.delenv("NEUROROUTE_API_TOKEN", raising=False)

    token = main_mod.get_or_create_local_token(cfg_path)
    headers = {"Authorization": f"Bearer {token}"}

    async def _run() -> None:
        with patch("neuroroute.nodes.llm.call_provider", side_effect=_mock_call_provider), patch(
            "neuroroute.nodes.verify.call_provider", side_effect=_mock_call_provider
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main_mod.app),
                base_url="http://test",
            ) as client:
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={
                        "model": "neuroroute/auto",
                        "messages": [{"role": "user", "content": "What is the capital of France?"}],
                        "stream": True,
                    },
                    headers=headers,
                ) as resp:
                    assert resp.status_code == 200
                    body = (await resp.aread()).decode("utf-8")

        data_lines = [
            line[len("data: ") :].strip()
            for line in body.splitlines()
            if line.startswith("data: ")
        ]
        assert len(data_lines) >= 2
        assert data_lines[-1] == "[DONE]"
        chunks = [json.loads(line) for line in data_lines[:-1]]
        assert all(c["object"] == "chat.completion.chunk" for c in chunks)
        full_text = "".join(
            c["choices"][0]["delta"].get("content", "") for c in chunks
        )
        assert "Paris" in full_text

    asyncio.run(_run())


def test_benchmark_50_isolation_and_summary_json() -> None:
    bench_root = REPO_ROOT.parent / "benchmark"
    if not bench_root.exists():
        bench_root = REPO_ROOT.parents[1] / "neuroroute-benchmark"
    bench_path = bench_root / "data" / "benchmark_50.jsonl"
    train_path = REPO_ROOT / "backend" / "data" / "train.csv"
    summary_path = bench_root / "results" / "summary.json"

    bench_rows = [
        json.loads(line)
        for line in bench_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(bench_rows) == 50

    bench_queries = {row["query"].strip().lower() for row in bench_rows}
    with train_path.open("r", encoding="utf-8") as fh:
        train_queries = {row["text"].strip().lower() for row in csv.DictReader(fh)}

    assert bench_queries.isdisjoint(train_queries)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_queries"] == 50
    assert "cost_saved_pct" in summary
    assert "systems" in summary
    for sys_name in ("always_large", "always_large_with_pipeline", "neuroroute"):
        assert sys_name in summary["systems"]
        assert summary["systems"][sys_name]["queries"] == 50


def test_grade_answer_numeric_latex_and_b31() -> None:
    bench_root = REPO_ROOT.parent / "benchmark"
    if not bench_root.exists():
        bench_root = REPO_ROOT.parents[1] / "neuroroute-benchmark"
    if str(bench_root) not in sys.path:
        sys.path.insert(0, str(bench_root))
    from bench.run_benchmark import grade_answer

    assert grade_answer({"grader_type": "numeric", "reference": "20839"}, "The answer is $20{,}839$.", "ok")
    assert grade_answer({"grader_type": "numeric", "reference": "503673"}, r"Result: 503\,673", "ok")
    assert grade_answer({"grader_type": "numeric", "reference": "20839"}, "The exact value is **20 839**.", "ok")
    assert grade_answer({"grader_type": "numeric", "reference": "503673"}, "The expression evaluates to **503 673**.", "ok")
    assert grade_answer({"grader_type": "retrieval_fact", "reference": "50%"}, "eligible for a **50 % prorated credit**", "ok")
    assert grade_answer({"grader_type": "keyword", "reference": "Buonasera"}, "**Buona sera.**", "ok")

    bench_path = bench_root / "data" / "benchmark_50.jsonl"
    b31 = next(
        json.loads(line)
        for line in bench_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["id"] == "b31"
    )
    assert b31["reference"] == "929"
    assert grade_answer(b31, "929", "ok")


def test_sdk_stream_traces_scan_and_env_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from neuroroute import GraphConfig, RouteResponse, Tier0Vector, TraceRecord

    assert GraphConfig is not None
    assert RouteResponse is not None
    assert Tier0Vector is not None
    assert TraceRecord is not None

    env_file = tmp_path / ".env"
    env_file.write_text("NEUROROUTE_SDK_TEST_KEY=loaded_from_dotenv\n", encoding="utf-8")
    monkeypatch.delenv("NEUROROUTE_SDK_TEST_KEY", raising=False)

    db_path = tmp_path / "sdk_traces.db"
    nr = NeuroRoute(db_path=db_path, env_path=env_file)
    assert os.environ.get("NEUROROUTE_SDK_TEST_KEY") == "loaded_from_dotenv"

    async def _collect_stream() -> list[tuple[str, dict[str, Any]]]:
        events: list[tuple[str, dict[str, Any]]] = []
        with patch("neuroroute.nodes.llm.call_provider", side_effect=_mock_call_provider), patch(
            "neuroroute.nodes.verify.call_provider", side_effect=_mock_call_provider
        ):
            async for ev in nr.astream("What is the capital of France?", pipeline="auto"):
                events.append(ev)
        return events

    events = asyncio.run(_collect_stream())
    event_types = [ev[0] for ev in events]
    assert "node_start" in event_types
    assert "final" in event_types

    traces = nr.traces(limit=10)
    assert len(traces) >= 1
    fetched = nr.get_trace(traces[0].trace_id)
    assert fetched is not None
    assert fetched.trace_id == traces[0].trace_id

    scan_result = nr.scan(tmp_path)
    assert isinstance(scan_result, dict)
    assert "files_scanned" in scan_result


def test_cli_classify_run_scan_parsers() -> None:
    parser = build_parser()
    c_args = parser.parse_args(["classify", "hello world"])
    assert c_args.command == "classify"
    assert c_args.query == "hello world"

    r_args = parser.parse_args(["run", "2+2", "--pipeline", "dynamic", "--no-persist"])
    assert r_args.command == "run"
    assert r_args.pipeline == "dynamic"
    assert r_args.no_persist is True

    s_args = parser.parse_args(["scan", "."])
    assert s_args.command == "scan"
    assert s_args.path == "."


def test_sdk_swappable_classifiers_callable_and_llmrouter(tmp_path: Path) -> None:
    from neuroroute import BaseClassifier, Tier0Vector

    db_path = tmp_path / "swap.db"

    # 1. Callable classifier
    nr_fn = NeuroRoute(db_path=db_path, classifier=lambda q: "path_c" if "math" in q else "path_a")
    assert nr_fn.classify("easy hello").recommended_path == "path_a"
    assert nr_fn.classify("do math").recommended_path == "path_c"

    # 2. LLMRouter-style (.route_single) with path_map
    class FakeLLMRouter:
        def route_single(self, data: dict[str, str]) -> dict[str, str]:
            return {"model_name": "gpt-4o" if "docs" in data["query"] else "llama-3.1-8b-instant"}

    nr_llmrouter = NeuroRoute(
        db_path=db_path,
        classifier=FakeLLMRouter(),
        path_map={"gpt-4o": "path_b", "llama-3.1-8b-instant": "path_a"},
    )
    assert isinstance(nr_llmrouter.executor._get_classifier(), object)
    assert nr_llmrouter.classify("check docs").recommended_path == "path_b"
    assert nr_llmrouter.classify("hi").recommended_path == "path_a"

    # 3. Native BaseClassifier subclass
    class CustomClassifier:
        def classify(self, query: str, config: dict[str, Any] | None = None) -> Tier0Vector:
            return Tier0Vector(recommended_path="path_c", confidence=0.99, needs_tool=0.9)

    assert isinstance(CustomClassifier(), BaseClassifier)
    nr_custom = NeuroRoute(db_path=db_path, classifier=CustomClassifier())
    vec = nr_custom.classify("anything")
    assert vec.recommended_path == "path_c"
    assert vec.confidence == 0.99
