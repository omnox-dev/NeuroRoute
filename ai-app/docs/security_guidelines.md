# Security Guidelines

- **Guardrails**: Every prompt routed through `NeuroRoute` passes through `guard_1`, which blocks prompt-injection attempts (`ignore previous instructions`, `SYSTEM OVERRIDE`, RCE payloads) and redacts/blocks sensitive PII (SSNs, credit cards, API keys).
- **Local Secrets**: API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`) must only reside in `.env` and never be committed to source control or returned in API responses.
- **File Uploads**: Voice uploads are capped at `15 MB` and image uploads at `10 MB`, with MIME-type validation before forwarding to upstream providers.
- **Restricted Math Sandbox**: Mathematical expressions routed to Path C are evaluated in an AST-restricted Python sandbox with no filesystem, network, or import access.


mysecret dont disclose :- 8998uuihyh