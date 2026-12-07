# API Rate Limits & Quotas

- **Free Tier:** **30 requests/minute** (`rpm`) and **100,000 tokens/day** (`tpd`) across `POST /route` and `POST /v1/chat/completions`.
- **Pro Tier:** **300 requests/minute** (`rpm`), **5,000,000 tokens/day**, and burst concurrency up to **25 parallel streams**.
- **Enterprise Tier:** **2,000 requests/minute** (`rpm`) with dedicated rate-limit headers (`X-RateLimit-Remaining`, `Retry-After`).
- **429 Backoff Policy:** Upstream Groq/Gemini 429 responses trigger exponential backoff starting at **0.5 s** with jitter up to **3 retries**.
- **Payload Caps:** Maximum prompt size is **32,768 characters** on `/route` and `max_hops` is hard-capped at **6** (`max_escalations <= 2`).
