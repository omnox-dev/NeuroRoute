# NeuroRoute

**NeuroRoute** is an in-process Python SDK and developer Studio for **running, orchestrating, and tracing routed AI pipelines** (Guardrails → Cache → Tier 0 Classifier → Dynamic/Static DAG Execution → BM25 Retrieval → AST Math Tools → Verifier → SQLite Telemetry).

## Repository Structure

- [`neuroroute-sdk/`](neuroroute-sdk/) — Core in-process Python SDK (`NeuroRoute`, `Tier0Classifier`, `GraphExecutor`, `TraceStore`, `adapt_classifier`).
- [`studio/`](studio/) — FastAPI backend + React DAG Workbench UI (`Live Router`, `Policy & Insights`, `Benchmark Report`).
- [`ai-app/`](ai-app/) — Multi-modal sample application (RAG, Voice, Image) using `neuroroute-sdk` in `router-only` mode.
- [`benchmark/`](benchmark/) — 50-query benchmark harness, corpus, `summary.json`, and PDF reports.

## Quickstart

```bash
pip install -e ./neuroroute-sdk
pip install -r studio/backend/requirements.txt
cd studio/backend
uvicorn app.main:app --host 127.0.0.1 --port 4000 --reload
```

> **Tier 0 Weights Note:** Benchmark v2 results use `tier0_v2_weights.json`; set `NEUROROUTE_WEIGHTS_PATH` to `neuroroute-sdk/neuroroute/assets/tier0_v2_weights.json` (the `.env` files are configured for this locally). The built-in SDK default remains v1 (`tier0_weights.json`).

## Latest 50-Query Benchmark (`benchmark/results/summary.json`)

| System | Accuracy | Errors | Total Cost | p50 Latency |
|---|---|---|---|---|
| `neuroroute` | **92.0%** (46/50) | 0 | `$0.013405` | `1117.64 ms` |
| `always_large_with_pipeline` | **92.0%** (46/50) | 0 | `$0.013677` | `1064.94 ms` |
| `always_large` | **50.0%** (25/50) | 0 | `$0.012752` | `1339.33 ms` |

On 50 queries, `neuroroute` matched `always_large_with_pipeline` at **92%** accuracy with ~2% lower total cost (`$0.013405` vs `$0.013677`). Both systems benefit from the shared pipeline (BM25 retrieval, guardrails, and AST math tools) compared to raw `always_large` (`50%`).
