# NeuroRoute AI App (Chat, RAG, Voice & Image Agents)

Multi-modal AI application built on top of `neuroroute-sdk`.

## Features
- **Chat & RAG (`/api/chat`, `/api/chat/stream`)**: Routes text queries through `NeuroRoute(corpus_dir="./docs")` (`auto` or `dynamic` pipeline) with live SSE token streaming.
- **Voice Agent (`/api/voice`)**: Transcribes mic recordings or audio uploads using Groq `whisper-large-v3-turbo`, then routes the transcript through `NeuroRoute`.
- **Image Agent (`/api/image`)**: Analyzes uploaded images using Gemini `gemini-2.5-flash`.
- **Router Performance (`/api/traces`)**: Inspects real-world routing distribution, latency, tokens, and cost stored in `ai_app_traces.db`.

## Run Locally
```powershell
cd C:\Users\Om\.gemini\antigravity\scratch\ai-app
C:\Users\Om\AppData\Local\Programs\Python\Python313\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload
```
Then open `http://127.0.0.1:8080`.
