# Deployment Runbook

## Prerequisites
- Python 3.11+ with `neuroroute` installed (`pip install -e C:\Users\Om\neuro\neuroroute-sdk`).
- Valid `GROQ_API_KEY` and `GEMINI_API_KEY` in `.env`.

## Starting the Application
1. Navigate to `C:\Users\Om\.gemini\antigravity\scratch\ai-app`.
2. Start the server on port `8080`:
   `uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload`
3. Open `http://127.0.0.1:8080` in your browser.

## Health & Rollback Checks
- Verify `/health` returns `{"status": "ok"}`.
- Check `ai_app_traces.db` for trace persistence and per-request cost tracking.
- If upstream rate limits (`HTTP 429`) occur, `neuroroute` applies exponential backoff with jitter up to 3 retries.
