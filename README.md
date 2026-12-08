<div align="center">

# NeuroRoute

**In-process Python SDK & Visual DAG Studio for routing, guardrailing, and tracing AI pipelines.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + Vite](https://img.shields.io/badge/Studio-React%20%2B%20Vite-61DAFB?style=flat-square&logo=react&logoColor=black)](studio/frontend/)
[![SQLite Traces](https://img.shields.io/badge/Telemetry-SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)](neuroroute-sdk/neuroroute/telemetry.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](#)

[Live AI-App Demo](https://neuroroute-mej5.onrender.com) · [Live Studio Demo](https://neuroroute-studio.onrender.com/) · [Live Benchmark](https://neuroroute-studio.onrender.com/benchmark-report/) · [SDK Docs](neuroroute-sdk/README.md)
</div>

---

## Overview

**NeuroRoute** wraps LLM selection—using either its built-in **&lt;1 ms pure-NumPy Tier 0 classifier** or a plugged-in external router like **LLMRouter**—inside an observable, composable **DAG execution pipeline** with guardrails, caching, BM25 retrieval, AST math tools, confidence-gated escalation, and local SQLite telemetry.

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

## Repository Layout

| Directory | Purpose | Stack |
|---|---|---|
| [`neuroroute-sdk/`](neuroroute-sdk/) | In-process SDK, `Tier0Classifier`, `GraphExecutor`, `TraceStore`, `adapt_classifier`, CLI | Python, NumPy, Pydantic, BM25, SQLite |
| [`studio/`](studio/) | Developer workbench: interactive DAG editor, Live Router, Policy Simulator, Insights | FastAPI + React + Vite + Tailwind |
| [`ai-app/`](ai-app/) | Multi-modal sample app (RAG, Voice, Image) using `neuroroute-sdk` in `router-only` mode | FastAPI + Vanilla JS + Groq/Gemini |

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

nr = NeuroRoute(corpus_dir="ai-app/docs")
result = nr.run("What are the upload size limits in security_guidelines.md?")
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

## Tier 0 Training Datasets (All Public Open-Source)

- **v1 (`tier0_weights.json`, SDK default):** Compact hand-built baseline dataset ([`train.csv`](studio/backend/data/train.csv)).
- **v2 (`tier0_v2_weights.json`, optional via `NEUROROUTE_WEIGHTS_PATH`):** Trained offline via [`train_tier0_v2.py`](studio/backend/train/train_tier0_v2.py) on deduplicated examples sampled from six public HuggingFace datasets (labels mapped from each dataset's task type):
  - `routellm/gpt4_dataset` (routing / complexity)
  - `openai/gsm8k` (math & multi-step reasoning)
  - `deepset/prompt-injections` (safety / adversarial detection)
  - `google-research-datasets/nq_open` (open-domain QA)
  - `hotpotqa/hotpot_qa` (multi-hop retrieval QA)
  - `databricks/databricks-dolly-15k` (general instruction following)

---

## Notes

- **Weights:** Built-in SDK default is `tier0_weights.json` (v1); set `NEUROROUTE_WEIGHTS_PATH=neuroroute-sdk/neuroroute/assets/tier0_v2_weights.json` to use v2.
- **Verifier:** `ver_c` adjusts response confidence scores; automatic retry/re-escalation on verifier rejection is planned next.
- **Policy Simulator:** `/simulate` maps graph edges dynamically from `neuroroute.graph.json` (`A`/`B`/`C` + custom `path_*` labels).
