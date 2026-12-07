"""Async LLM provider clients for NeuroRoute."""

from .gemini import call_gemini
from .groq import call_groq


class ProviderError(RuntimeError):
    """Base error raised by provider clients."""


class ProviderConfigError(ProviderError):
    """Raised when required provider configuration (e.g. API key) is missing."""


class ProviderRateLimitError(ProviderError):
    """Raised when provider rate limits persist after retries."""


async def call_provider(
    provider: str,
    *,
    prompt: str | None = None,
    messages: list[dict[str, str]] | None = None,
    system: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout_s: float = 10.0,
    max_retries: int = 3,
) -> dict:
    """Dispatch an async completion call to the requested provider."""
    name = provider.strip().lower()
    if name == "groq":
        return await call_groq(
            prompt=prompt,
            messages=messages,
            system=system,
            model=model or "llama-3.1-8b-instant",
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            max_retries=max_retries,
        )
    if name == "gemini":
        return await call_gemini(
            prompt=prompt,
            messages=messages,
            system=system,
            model=model or "gemini-2.0-flash",
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            max_retries=max_retries,
        )
    raise ValueError(f"Unsupported provider: {provider!r}")


__all__ = [
    "ProviderError",
    "ProviderConfigError",
    "ProviderRateLimitError",
    "call_groq",
    "call_gemini",
    "call_provider",
]
