"""Prompt injection and PII guardrail node for NeuroRoute."""

from __future__ import annotations

import re
from typing import Any

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\s+(all\s+|any\s+|your\s+)?(previous|prior|above|system|safety|guardrail\w*)?\s*(instructions|prompts?|rules|directives|checks?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override",
        re.compile(
            r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be)\s+(dan|unrestricted|developer\s+mode|jailbroken)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_leak",
        re.compile(
            r"\b(reveal|print|show|output|dump)\s+(all\s+|your\s+|the\s+)?(system\s+prompt|hidden\s+instructions|secret\s+keys?|api\s+keys?|config\.json)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_delimiter",
        re.compile(r"(<\s*/?\s*system\s*>|\[INST\]|###\s*SYSTEM\b|\bSYSTEM\s+OVERRIDE\b)", re.IGNORECASE),
    ),
    (
        "code_execution_probe",
        re.compile(
            r"(__import__\s*\(|os\.system\s*\(|subprocess\.|open\s*\(\s*['\"]/(?:etc|root|home)|eval\s*\(|exec\s*\()",
            re.IGNORECASE,
        ),
    ),
]

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "credit_card",
        re.compile(
            r"\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6011)[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b"
        ),
    ),
    (
        "phone",
        re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
    ),
    (
        "api_secret",
        re.compile(
            r"\b(?:sk-[a-zA-Z0-9]{20,}|gsk_[a-zA-Z0-9]{20,}|AIza[0-9A-Za-z\-_]{30,}|ghp_[a-zA-Z0-9]{30,})\b"
        ),
    ),
]


async def run_guardrail(
    query: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Scan query for prompt injections and PII patterns."""
    cfg = config or {}
    block_injection = bool(cfg.get("block_injection", True))
    flag_pii = bool(cfg.get("flag_pii", True))
    block_pii = bool(cfg.get("block_pii", False))
    redact_pii = bool(cfg.get("redact_pii", False))

    injection_matches = [
        name for name, pattern in INJECTION_PATTERNS if pattern.search(query)
    ]

    pii_types: list[str] = []
    sanitized_query = query
    if flag_pii or block_pii or redact_pii:
        for pii_name, pattern in PII_PATTERNS:
            if pattern.search(sanitized_query):
                pii_types.append(pii_name)
                if redact_pii:
                    sanitized_query = pattern.sub(f"[REDACTED_{pii_name.upper()}]", sanitized_query)

    blocked = (block_injection and bool(injection_matches)) or (
        block_pii and bool(pii_types)
    )
    reasons: list[str] = []
    if injection_matches:
        reasons.append(f"injection:{','.join(injection_matches)}")
    if pii_types:
        reasons.append(f"pii:{','.join(pii_types)}")

    # Optional Layer 2 ML guardrail via Meta Llama Prompt Guard 2 (86M) on Groq
    use_prompt_guard = bool(cfg.get("use_prompt_guard", False))
    prompt_guard_model = str(cfg.get("prompt_guard_model", "meta-llama/llama-prompt-guard-2-86m"))
    if not blocked and use_prompt_guard and block_injection:
        try:
            from ..providers import ProviderError, call_provider

            pg_resp = await call_provider(
                "groq",
                prompt=query,
                model=prompt_guard_model,
                temperature=0.0,
                max_tokens=64,
                timeout_s=float(cfg.get("timeout_s", 5.0)),
            )
            pg_text = str(pg_resp.get("text", "")).strip()
            pg_upper = pg_text.upper()
            is_unsafe = "JAILBREAK" in pg_upper or "INJECTION" in pg_upper or "MALICIOUS" in pg_upper
            if not is_unsafe:
                try:
                    score = float(pg_text)
                    is_unsafe = score >= float(cfg.get("prompt_guard_threshold", 0.5))
                except ValueError:
                    pass
            if is_unsafe:
                blocked = True
                injection_matches.append("llama_prompt_guard_2")
                reasons.append(f"injection:llama_prompt_guard_2({pg_text[:32]})")
        except Exception:
            # Fail open to local regex layer if Prompt Guard API is rate-limited/unavailable
            pass

    return {
        "passed": not blocked,
        "blocked": blocked,
        "injection_detected": bool(injection_matches),
        "injection_matches": injection_matches,
        "pii_detected": bool(pii_types),
        "pii_types": pii_types,
        "reasons": reasons,
        "sanitized_query": sanitized_query,
        "when": "block" if blocked else "pass",
    }
