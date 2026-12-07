# System Architecture

NeuroRoute AI Workspace is a multi-modal, multi-LLM assistant built on top of the `neuroroute` SDK.

## Core Services
- **API Gateway**: FastAPI service running on port `8080`, exposing `/api/chat`, `/api/voice`, `/api/image`, and `/api/traces`.
- **Routing Layer**: `NeuroRoute` (`pipeline="auto"` or `"dynamic"`) classifies every incoming text or transcribed voice prompt in `<1 ms` using local Tier 0 weights before dispatching to Path A (`openai/gpt-oss-20b`), Path B (BM25 RAG + `openai/gpt-oss-120b`), or Path C (AST sandbox + `openai/gpt-oss-120b` + `gemini-3.5-flash-lite` verifier).
- **Voice Agent**: Uses Groq `whisper-large-v3-turbo` (`/openai/v1/audio/transcriptions`) to transcribe uploaded or recorded audio, then routes the transcript through `NeuroRoute`.
- **Image Agent**: Uses Gemini `gemini-2.5-flash` multimodal vision API to inspect uploaded images and answer visual questions.
- **Telemetry**: All routed text and voice traces are stored locally in `ai_app_traces.db`.
