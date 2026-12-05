# NeuroRoute — Implementation Plan
**Product:** Privacy-First Visual AI Routing Middleware & SDK (`pip install neuroroute` + `neuroroute studio`)
**Workspace:** `C:\Users\Om\neuro`

---

## 1. Target Repository Structure
 
```text
C:\Users\Om\neuro\
├── IMPLEMENTATION_PLAN.md
├── neuroroute.graph.json          # Canonical routing graph (committed to git)
├── prices.yaml                    # Provider list prices (with effective date)
├── pyproject.toml                 # CLI (`neuroroute studio`, `neuroroute serve`) + SDK
├── wireframes/                    # Architectural wireframes (screen1..3)
├── frontend/                      # React 19 + TypeScript + Tailwind + React Flow + Recharts
│   └── dist/                      # Built static bundle served by `neuroroute studio`
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI app, CORS, local bearer auth, SSE, OpenAI proxy
│   │   ├── schema.py              # Pydantic v2 models for graph, trace, route, simulate
│   │   ├── validator.py           # DAG cycle check, max_hops, max_escalations enforcement
│   │   ├── engine.py              # Graph executor, confidence gate, escalation loop
│   │   ├── tier0.py               # Lightweight TF-IDF + NumPy classifier (<15 ms)
│   │   ├── scanner.py             # Offline Python AST + JS/TS regex repo scanner
│   │   ├── telemetry.py           # traced() decorator, SQLite persistence, cost math
│   │   ├── nodes/
│   │   │   ├── cache.py           # Exact/normalized hash (+ optional embedding cache)
│   │   │   ├── guardrail.py       # Injection & PII blocker
│   │   │   ├── retrieve.py        # BM25 + optional embeddings over local corpus
│   │   │   ├── tools.py           # Restricted Python AST arithmetic/expression sandbox
│   │   │   ├── llm.py             # Small/Large LLM caller + 3x parallel sampling
│   │   │   └── verify.py          # Independent verifier (sees question, evidence, answer)
│   │   └── providers/
│   │       ├── groq.py            # Async httpx client, timeouts, retries, 429 backoff
│   │       └── gemini.py          # Async httpx client for independent verifier
│   ├── train/
│   │   ├── train_classifier.py    # Trains LogReg offline -> exports tier0_weights.json
│   │   └── tier0_weights.json     # Portable weights (<500 KB, zero sklearn at runtime)
│   ├── bench/
│   │   └── run_benchmark.py       # 50-query benchmark + 3 ablations -> CSV + summary.json
│   ├── data/
│   │   ├── train.csv              # 300-600 labeled queries (isolated from benchmark)
│   │   ├── benchmark_50.jsonl     # 50 test queries (10/12/10/8/10 split)
│   │   └── corpus/                # Local markdown docs for Path B retrieval
│   └── tests/
│       ├── test_validator.py      # Cycle detection, max_hops, escalation caps
│       ├── test_policy.py         # Pure routing thresholds & risk guardrails
│       └── test_telemetry.py      # Cost math & traced() accounting
├── neuroroute/                    # Lightweight in-process Python SDK + CLI entrypoints
│   ├── __init__.py                # Exports NeuroRoute(graph_path="neuroroute.graph.json")
│   ├── sdk.py                     # In-process runner (no sidecar required in prod)
│   └── cli.py                     # `neuroroute studio` & `neuroroute serve`
└── results/
    ├── benchmark_latest.csv
    └── summary.json
```

---

## 2. Canonical `neuroroute.graph.json` Contract

Every pipeline on the visual canvas compiles to this JSON schema. Both `neuroroute studio` and the in-process `NeuroRoute()` SDK execute it identically.

```json
{
  "version": "1.0",
  "defaults": {
    "max_hops": 6,
    "max_escalations": 2,
    "timeout_ms": 10000,
    "confidence_threshold": 0.75
  },
  "pipelines": {
    "auto": {
      "entry": "cache_1",
      "nodes": [
        { "id": "cache_1", "type": "cache", "config": { "mode": "exact_normalized" } },
        { "id": "guard_1", "type": "guardrail", "config": { "block_injection": true, "flag_pii": true } },
        {
          "id": "tier0_1",
          "type": "tier0_classifier",
          "config": {
            "reasoning_depth_b": 0.40,
            "needs_retrieval_b": 0.50,
            "needs_tool_c": 0.50,
            "domain_risk_c": 0.60
          }
        },
        { "id": "llm_a", "type": "llm", "config": { "provider": "groq", "model": "llama-3.1-8b-instant", "samples": 3, "temp": 0.7 } },
        { "id": "gate_a", "type": "confidence_gate", "config": { "threshold": 0.75 } },
        { "id": "ret_b", "type": "retrieve", "config": { "top_k": 3 } },
        { "id": "llm_b", "type": "llm", "config": { "provider": "groq", "model": "llama-3.3-70b-versatile", "samples": 1, "temp": 0.2 } },
        { "id": "tool_c", "type": "tool", "config": { "sandbox": "restricted_ast" } },
        { "id": "llm_c", "type": "llm", "config": { "provider": "groq", "model": "llama-3.3-70b-versatile", "samples": 1, "temp": 0.1 } },
        { "id": "ver_c", "type": "verifier", "config": { "provider": "gemini", "model": "gemini-2.0-flash" } }
      ],
      "edges": [
        { "from": "cache_1", "to": "guard_1", "when": "miss" },
        { "from": "guard_1", "to": "tier0_1", "when": "pass" },
        { "from": "tier0_1", "to": "llm_a", "when": "path_a" },
        { "from": "tier0_1", "to": "ret_b", "when": "path_b" },
        { "from": "tier0_1", "to": "tool_c", "when": "path_c" },
        { "from": "llm_a", "to": "gate_a", "when": "always" },
        { "from": "gate_a", "to": "llm_b", "when": "escalate" },
        { "from": "ret_b", "to": "llm_b", "when": "always" },
        { "from": "tool_c", "to": "llm_c", "when": "always" },
        { "from": "llm_c", "to": "ver_c", "when": "always" }
      ]
    }
  }
}
```

---

## 3. Phased Execution Plan

### Phase 1: Backend Skeleton, Validator & DAG Engine
* **Goal:** A working local FastAPI middleware that executes `neuroroute.graph.json` with real Groq/Gemini calls, SQLite traces, and strict safety guards.
* **Key Tasks:**
  1. Create `backend/app/schema.py` (Pydantic v2) and `backend/app/validator.py`:
     * Reject cycles on normal edges; allow `when: "escalate"` only if target tier is strictly higher.
     * Enforce `max_hops <= 6`, `max_escalations <= 2`, and `timeout_ms <= 10000`.
  2. Implement `backend/app/providers/{groq,gemini}.py` using `async httpx` with per-call timeouts, exponential backoff on HTTP 429, and provider fallback.
  3. Implement `backend/app/telemetry.py` (`traced()` decorator recording `start_ms`, `end_ms`, real provider `usage` tokens, USD cost from `prices.yaml`, and SQLite JSON trace persistence).
  4. Implement `backend/app/engine.py` + `nodes/{cache,guardrail,llm,retrieve,tools,verify}.py`.
  5. Implement `backend/app/main.py`:
     * `POST /v1/chat/completions` (OpenAI-compatible; disambiguates pipeline via `model="neuroroute/<name>"` or `x-neuroroute-pipeline` header, defaulting to `auto`).
     * `POST /route` and `GET /route/stream?q=...` (SSE events: `tier0`, `node_start`, `node_end`, `escalation`, `final`).
     * `GET /health` and local security (`nr_local_...` bearer token in `~/.neuroroute/config.json` + CORS locked to `http://127.0.0.1:4000`).
* **Verify:** `pytest backend/tests` passes; `POST /v1/chat/completions` with `model="neuroroute/auto"` returns a valid response and writes a trace to SQLite.

### Phase 2: Lightweight Tier 0 Classifier, Offline AST Scanner & Benchmark
* **Goal:** Sub-15 ms local classification with zero heavy runtime bloat, offline repo scanning, and reproducible 50-query proof.
* **Key Tasks:**
  1. Build `backend/train/train_classifier.py`: train Logistic Regression on `data/train.csv` (300–600 queries, ≥100 hand-verified), evaluate held-out accuracy & confusion matrix, and export vocabulary + weights to `tier0_weights.json`.
  2. Implement `backend/app/tier0.py`: pure-NumPy TF-IDF + handcrafted feature extractor (`< 15 ms`, zero `scikit-learn` import at runtime).
  3. Implement `backend/app/scanner.py` + `GET /scan`:
     * Walks a local repo directory using Python `ast` and JS/TS regexes (no LLM calls, no network).
     * Detects FastAPI/Express/Next.js routes and existing AI SDK calls (`openai`, `groq`, `google-generativeai`, `ollama`).
     * Returns React Flow `nodes` and `edges` JSON pre-wired to NeuroRoute filters.
  4. Build `backend/bench/run_benchmark.py`: runs `data/benchmark_50.jsonl` against Always-Large baseline, NeuroRoute, and 3 ablations (`no_escalation`, `no_verifier`, `always_small`) with concurrency cap (3–5) and checkpoint resume. Outputs `results/benchmark_latest.csv` and `results/summary.json`.
* **Verify:** `python backend/bench/run_benchmark.py` completes all 50 queries and writes `results/summary.json`.

### Phase 3: Wire `frontend/` to Live Backend & Editable Canvas
* **Goal:** Turn the existing wireframe UI in `C:\Users\Om\neuro\frontend` into a live, interactive middleware studio.
* **Key Tasks:**
  1. Connect `DagCanvas.tsx` to `GET /scan` (auto-populate app routes + filter graph) and `POST /graph` (validate & save `neuroroute.graph.json`).
  2. Add **Canvas Authoring**: left node palette (`Cache`, `Guardrail`, `Tier 0`, `Small LLM`, `RAG`, `Large LLM`, `Confidence Gate`, `Verifier`), edge creation, **"Add Unlinked Route"** manual button, and a right-side Node Inspector to edit model/threshold settings.
  3. Connect `LiveRouterScreen.tsx` to `GET /route/stream` (real SSE animation), `BenchmarkScreen.tsx` to `GET /benchmark/results` + `POST /benchmark/run`, and `InsightsScreen.tsx` to `POST /simulate`.
* **Verify:** `npm run build` succeeds; editing a threshold on the canvas updates `neuroroute.graph.json` and immediately changes live `/route/stream` behavior.

### Phase 4: Package as `pip install neuroroute` CLI + In-Process SDK
* **Goal:** Single-command local developer experience (`neuroroute studio`) and zero-overhead production SDK (`from neuroroute import NeuroRoute`).
* **Key Tasks:**
  1. Create `pyproject.toml` with lean core dependencies (`fastapi`, `uvicorn`, `httpx`, `pydantic`, `numpy`, `pyyaml`, `rank-bm25`) and optional extras (`[embeddings]`, `[train]`).
  2. Implement `neuroroute/sdk.py`: loads `neuroroute.graph.json` + `tier0_weights.json` in-process for Python production apps (no sidecar needed).
  3. Implement `neuroroute/cli.py`:
     * `neuroroute studio`: generates/loads local bearer token, starts FastAPI on `127.0.0.1:4000`, serves bundled `frontend/dist`, and opens the browser.
     * `neuroroute serve`: headless sidecar proxy for Node/TS/Go apps.
* **Verify:** `pip install -e .` followed by `neuroroute studio` in a separate test repo scans the repo, opens the Studio UI, and routes a real request.
