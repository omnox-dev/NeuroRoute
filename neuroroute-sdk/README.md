# NeuroRoute SDK

Privacy-first AI routing SDK for Python. Combines a local pure-NumPy **Tier 0 classifier** (`<1 ms`, zero `scikit-learn` at runtime) with DAG execution, guardrails, BM25 retrieval, restricted AST math evaluation, and local SQLite telemetry (`~/.neuroroute/traces.db`).

---

## Installation

```powershell
# From PyPI (once published)
pip install neuroroute

# Or from a local wheel / editable checkout
pip install -e ./neuroroute-sdk
```

### Environment Variables
Create a `.env` file in your project root (auto-loaded by `NeuroRoute()`):

```env
GROQ_API_KEY=your_groq_key
GEMINI_API_KEY=your_gemini_key
```

---

## Usage Patterns

### 1. Router-Only Mode (`nr.classify()`) — Recommended for Existing Apps
If your app already owns its own LLM clients, RAG pipeline, or Voice/Image agents, use NeuroRoute purely as a `<1 ms` decision layer:

```python
from neuroroute import NeuroRoute

nr = NeuroRoute()
decision = nr.classify("What is the maximum image upload size?")

print(decision.recommended_path)  # "path_a" | "path_b" | "path_c"
print(decision.needs_retrieval)   # float 0..1
print(decision.needs_tool)        # float 0..1
print(decision.domain_risk)       # float 0..1
print(decision.confidence)        # float 0..1
```

### 2. Full Managed Routing (`nr.run()` / `nr.arun()`)
Let NeuroRoute execute the entire DAG (`cache -> guardrail -> tier0 -> retrieve/tool -> llm -> verifier`) and persist traces automatically:

```python
from neuroroute import NeuroRoute

nr = NeuroRoute(corpus_dir="./docs")

# Static canonical DAG (Path A / B / C)
resp = nr.run("According to our docs, what is the upload limit?", pipeline="auto")
print(resp.path_taken, resp.model, resp.total_cost_usd)
print(resp.answer)

# Dynamic per-query DAG & budget composer
dyn = nr.run("Compute (734 * 29) + 64 - 511", pipeline="dynamic")
print(dyn.budget_tier, dyn.answer)
```

### 3. In-Process Event & Token Streaming (`nr.astream()`)
```python
import asyncio
from neuroroute import NeuroRoute

async def main():
    nr = NeuroRoute(corpus_dir="./docs")
    async for event_type, payload in nr.astream("What is the capital of Japan?"):
        if event_type == "token":
            print(payload["delta"], end="", flush=True)
        elif event_type == "final":
            print(f"\n[Path {payload['path_taken']} | ${payload['total_cost_usd']:.6f}]")

asyncio.run(main())
```

---

## Configuration Options

`NeuroRoute(...)` accepts optional overrides (falling back to bundled defaults in `neuroroute/assets/`):

| Parameter | Default | Description |
|---|---|---|
| `graph_path` | Bundled `neuroroute.graph.json` | Custom DAG config (`nodes`, `edges`, `defaults`) |
| `weights_path` | Bundled `tier0_weights.json` | Custom Tier 0 classifier weights |
| `prices_path` | Bundled `prices.yaml` | Custom token pricing table |
| `corpus_dir` | `None` | Folder of `.md`/`.txt` docs for local BM25 retrieval |
| `db_path` | `~/.neuroroute/traces.db` | SQLite trace database path |
| `env_path` | `.env` in CWD | Explicit `.env` file to load |

---

## Trace Inspection & Repo Scanning

```python
from neuroroute import NeuroRoute

nr = NeuroRoute()

# List recent traces from ~/.neuroroute/traces.db
for t in nr.traces(limit=10):
    print(t.trace_id, t.path_taken, t.total_latency_ms, t.total_cost_usd)

# Fetch a single trace by ID
trace = nr.get_trace("nr_...")

# Offline AST/regex scan of a repository for AI SDK calls and routes
report = nr.scan("./my-app")
```

---

## CLI Commands

```powershell
# Local <1 ms Tier 0 classification
neuroroute classify "Compute (2**18 - 1) % 997."

# Execute a query end-to-end
neuroroute run "What is the capital of Switzerland?" --pipeline auto

# Scan a repo for AI SDK calls
neuroroute scan ./my-app

# Start headless OpenAI-compatible proxy (http://127.0.0.1:4000/v1)
neuroroute serve --port 4000

# Launch Studio UI (requires studio/ or neuroroute-studio)
neuroroute studio --port 4000
```

---

## Known Limitations

- **Tier 0 generalization:** The bundled classifier performs best on query styles similar to its training set and may miss domain-specific RAG phrasing in a new app without keyword rules, BM25 relevance checks, or retraining on app-specific data.
- **Supported providers:** Built-in LLM execution currently supports `groq` and `gemini` (`call_provider()`). For OpenAI/Anthropic/other providers, use `nr.classify()` in router-only mode and dispatch to your own clients.
- **Guardrail specificity:** Deterministic injection/PII regex rules in `neuroroute/nodes/guardrail.py` target common patterns and benchmark prompts and are not a substitute for full defense-in-depth on unseen jailbreaks.
