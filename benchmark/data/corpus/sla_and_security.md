# SLA & Security Baseline

- **Availability Target:** Production routing tier guarantees **99.95% monthly uptime**.
- **SLA Credit Tiers:**
  - `99.0% – 99.94%`: **10% monthly credit**
  - `95.0% – 98.99%`: **25% monthly credit**
  - Below `95.0%`: **50% monthly credit**
- **Latency SLO:** Tier 0 local classification must complete in **under 15 ms** (p99); cached responses target **under 5 ms**.
- **Local Auth & CORS:** Local Studio binds strictly to `127.0.0.1:4000` with `nr_local_` bearer tokens stored at `~/.neuroroute/config.json` (`0600` permissions).
- **Trace Retention:** SQLite trace logs (`neuroroute_traces.db`) are retained locally for **30 days** by default; PII fields (SSN, credit card, API secrets) are blocked or redacted before upstream provider calls.
