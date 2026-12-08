<div align="center">

# NeuroRoute

**In-process Python SDK & Visual DAG Studio for routing, guardrailing, and tracing AI pipelines.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + Vite](https://img.shields.io/badge/Studio-React%20%2B%20Vite-61DAFB?style=flat-square&logo=react&logoColor=black)](studio/frontend/)
[![SQLite Traces](https://img.shields.io/badge/Telemetry-SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)](neuroroute-sdk/neuroroute/telemetry.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](#)

[Live AI-App Demo](https://neuroroute-mej5.onrender.com) · [SDK Docs](neuroroute-sdk/README.md) · [Benchmark Summary](benchmark/results/summary.json) · [Benchmark PDF](benchmark/results/BENCHMARK_INPUT_OUTPUT_REPORT.pdf)

</div>

---

## Why NeuroRoute?

Sending every prompt straight to a large LLM (`always_large`) is expensive, unguarded, and still hallucinates on private docs. **NeuroRoute** wraps model selection—using either its built-in **&lt;1 ms pure-NumPy Tier 0 classifier** or a plugged-in external router like **LLMRouter**—inside an observable, composable **DAG execution pipeline** with guardrails, caching, BM25 retrieval, AST math tools, confidence-gated escalation, and local SQLite telemetry.

> **Honest Benchmark Takeaway:** On our 50-query evaluation set, `neuroroute` matched `always_large_with_pipeline` at **92.0% accuracy** (`46/50`) at **~2% lower cost** (`$0.013405` vs `$0.013677`). Both outperformed raw `always_large` (**50.0%**) due to the shared pipeline (BM25 retrieval, guardrails, and AST math tools); routing matched pipeline accuracy at lower trivial-query cost without yet proving a routing-only accuracy gain.

---

## Architecture & Routing DAG

```mermaid
flowchart LR
    Q(["User Query"]) --> C{"Cache<br/>(exact / norm)"}
    C -- hit --> OUT(["Response + Trace"])
    C -- miss --> G{"Guardrail<br/>(PII / Injection)"}
    G -- block --> BLK(["Blocked Response"])
    G -- pass --> T0["Tier 0 Classifier<br/>(&lt;1 ms NumPy or LLMRouter)"]

    T0 -- "path_a (easy)" --> LA["Small LLM<br/>(gpt-oss-20b)"]
    LA --> GATE{"Confidence Gate<br/>(&lt; 0.75)"}
    GATE -- pass --> OUT
    GATE -- escalate --> LB

    T0 -- "path_b (rag / moderate)" --> RET["BM25 Retriever"] --> LB["Large LLM<br/>(gpt-oss-120b)"] --> OUT
    T0 -- "path_c (math / hard)" --> TOOL["Restricted AST Tool"] --> LC["Large LLM<br/>(gpt-oss-120b)"] --> VER["Verifier<br/>(confidence check)"] --> OUT

    OUT -.-> DB[("SQLite TraceStore")]
```

---

## Benchmark Results (50 Queries, Live Tier 0 v2)

> **Weights Note:** Benchmark results use **Tier 0 v2** (`tier0_v2_weights.json`); set `NEUROROUTE_WEIGHTS_PATH` to `neuroroute-sdk/neuroroute/assets/tier0_v2_weights.json`. The built-in SDK default remains **v1** (`tier0_weights.json`).

| System | Accuracy | Correct | Errors | Total Cost (USD) | p50 Latency | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|
| **`neuroroute`** | **92.0%** | 46 / 50 | 0 | `$0.013405` | `1117.6 ms` | `4158.0 ms` |
| `always_large_with_pipeline` | **92.0%** | 46 / 50 | 0 | `$0.013677` | `1064.9 ms` | `3702.0 ms` |
| `always_large` (raw LLM) | **50.0%** | 25 / 50 | 0 | `$0.012752` | `1339.3 ms` | `3008.2 ms` |

---

## Repository Layout

| Directory | Purpose | Stack |
|---|---|---|
| [`neuroroute-sdk/`](neuroroute-sdk/) | In-process SDK, `Tier0Classifier`, `GraphExecutor`, `TraceStore`, `adapt_classifier`, CLI | Python, NumPy, Pydantic, BM25, SQLite |
| [`studio/`](studio/) | Developer workbench: interactive DAG editor, Live Router, Policy Simulator, Insights | FastAPI + React + Vite + Tailwind |
| [`ai-app/`](ai-app/) | Multi-modal sample app (RAG, Voice, Image) using `neuroroute-sdk` in `router-only` mode | FastAPI + Vanilla JS + Groq/Gemini |
| [`benchmark/`](benchmark/) | 50-query eval harness, local corpus, `summary.json`, and PDF report generator | Python, ReportLab, Static HTML |

---

## Quickstart (Developer Setup)

<details open>
<summary><strong>1. Install SDK &amp; Run Studio (Local Workbench)</strong></summary>

```bash
pip install -e ./neuroroute-sdk
pip install -r studio/backend/requirements.txt

# Optional: enable Tier 0 v2 weights (default is v1)
export NEUROROUTE_WEIGHTS_PATH=neuroroute-sdk/neuroroute/assets/tier0_v2_weights.json

cd studio/backend
uvicorn app.main:app --host 127.0.0.1 --port 4000 --reload
```

Open `http://127.0.0.1:4000` and paste your `nr_local_...` token from `~/.neuroroute/config.json` (or `NEUROROUTE_API_TOKEN`) into **Connect Local API**.

</details>

<details>
<summary><strong>2. Use the Python SDK Directly (In-Process)</strong></summary>

```python
from neuroroute import NeuroRoute

nr = NeuroRoute(corpus_dir="benchmark/data/corpus")
result = nr.run("What is the refund window in refund_policy_v2.md?")
print(result.path_taken, result.model, result.total_cost_usd)
print(result.answer)
```

Plug in an external router (e.g., **LLMRouter** `MetaRouter` or any Python callable):

```python
nr = NeuroRoute(
    classifier=my_llmrouter,
    path_map={
        "llama-3.1-8b-instant": "path_a",
        "openai/gpt-oss-120b": "path_b",
        "o3-mini": "path_c",
    },
)
```

</details>

<details>
<summary><strong>3. Run AI-App &amp; Test Suite</strong></summary>

```bash
# Run AI-App (http://127.0.0.1:8080)
pip install -e ./ai-app
cd ai-app && uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload

# Run Backend & SDK Tests
cd studio/backend && pytest tests -v
```

</details>

---

## Known Limits & Roadmap

- **Default Weights:** SDK defaults to v1 (`tier0_weights.json`) for backward test compatibility; set `NEUROROUTE_WEIGHTS_PATH` for v2 (`tier0_v2_weights.json`).
- **Verifier Scope:** `ver_c` adjusts response confidence scores today; automatic retry/re-escalation on verifier rejection is planned next.
- **Policy Simulator:** `/simulate` maps graph edges dynamically from `neuroroute.graph.json` (`A`/`B`/`C` + custom `path_*` labels), while custom cost/latency weights per new node type remain heuristic.
