# NeuroRoute

Privacy-first visual AI routing middleware, in-process Python SDK, local FastAPI studio, and 50-query evaluation suite.

## Architecture

- **Tier 0 Classifier (`backend/app/tier0.py`)**: Pure-NumPy `<1 ms` router trained on `backend/data/train.csv` (`backend/train/tier0_weights.json`) that classifies incoming prompts into Path A (trivial), Path B (retrieval/tools), or Path C (multi-step reasoning).
- **DAG Engine & Validator (`backend/app/schema.py`, `validator.py`, `engine.py`)**: Enforces acyclic routing graphs, tier escalation, hop limits (`max_hops=6`), escalation caps (`max_escalations=2`), and per-request timeouts (`timeout_ms=10000`).
- **Dynamic Composer (`backend/app/composer.py`)**: Per-query graph and budget allocator (`pipeline="dynamic"`).
- **Execution Nodes (`backend/app/nodes/`)**: Exact/normalized cache, PII & prompt-injection guardrails (`guardrail.py`), BM25/local corpus retrieval (`retrieve.py`), restricted AST math sandbox (`tools.py`), Groq/Gemini LLM adapters (`llm.py`), and independent verifier (`verify.py`).
- **Telemetry (`backend/app/telemetry.py`)**: Local SQLite `TraceStore` recording per-node latency, tokens, cost (`prices.yaml`), and routing decisions.
- **Live Studio (`frontend/`)**: React + Vite UI with zero mock data or synthetic fallbacks (`LiveRouterScreen`, `DagCanvas`, `BenchmarkScreen`, `InsightsScreen`).
- **SDK & CLI (`neuroroute/`)**: In-process Python SDK (`NeuroRoute`), CLI, and OpenAI-compatible `/v1/chat/completions` endpoint with SSE streaming.

## Quickstart

### 1. Environment
Create a `.env` file in the repository root with your API keys (never commit `.env`):

```env
GROQ_API_KEY=your_groq_key
GEMINI_API_KEY=your_gemini_key
```

### 2. Backend & Tests
```powershell
cd C:\Users\Om\neuro\backend
pytest tests -v
uvicorn app.main:app --reload --port 8000
```

### 3. Frontend
```powershell
cd C:\Users\Om\neuro\frontend
npm install
npm run build
```

### 4. Running the Benchmark
Back up `results/` before running a fresh full-suite evaluation **without** `--resume` so every system runs against the same code:

```powershell
cd C:\Users\Om\neuro
Copy-Item -Recurse results results_backup
python backend/bench/run_benchmark.py
```

## Known Limitations & Benchmark Caveats

- **Guardrail generalization**: The deterministic guardrail rules in `backend/app/nodes/guardrail.py` closely match the 10 adversarial prompts (`b41`–`b50`) in `backend/data/benchmark_50.jsonl`. A 10/10 block rate on those prompts is **not** evidence that the rules generalize to unseen jailbreaks or prompt injections.
- **Escalation threshold with `samples: 1`**: In `neuroroute.graph.json`, `llm_a` uses `samples: 1` (confidence `0.85` unless hedging), so confidence-gated escalation at `0.75` rarely fires when Tier 0 confidence is `>= 0.36`.
- **Verifier scope**: `ver_c` in `neuroroute.graph.json` has no outgoing edge, so it adjusts the confidence score and adds latency/cost without rewriting the final answer.
- **Benchmark pipeline mode**: `backend/bench/run_benchmark.py` evaluates the static `auto` pipeline rather than `pipeline="dynamic"`.
