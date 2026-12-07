"""Exact and normalized hash cache node for NeuroRoute."""

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_query(text: str) -> str:
    """Normalize query text by trimming, lowercasing, and collapsing whitespace."""
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def make_cache_key(text: str, mode: str = "exact_normalized") -> str:
    """Compute a deterministic SHA-256 key for the query under the given mode."""
    normalized = text if mode == "exact" else normalize_query(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class ResponseCache:
    """Bounded in-memory LRU cache with optional TTL."""

    def __init__(self, max_entries: int = 2048, ttl_seconds: float | None = 3600.0) -> None:
        self.max_entries = max(1, max_entries)
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, query: str, mode: str = "exact_normalized") -> tuple[bool, str, Any | None]:
        key = make_cache_key(query, mode=mode)
        item = self._store.get(key)
        if item is None:
            return False, key, None
        ts, value = item
        if self.ttl_seconds is not None and (time.monotonic() - ts) > self.ttl_seconds:
            del self._store[key]
            return False, key, None
        self._store.move_to_end(key)
        return True, key, value

    def set(self, query: str, value: Any, mode: str = "exact_normalized") -> str:
        key = make_cache_key(query, mode=mode)
        self._store[key] = (time.monotonic(), value)
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)
        return key

    def clear(self) -> None:
        self._store.clear()


DEFAULT_CACHE = ResponseCache()


async def run_cache(
    query: str,
    config: dict[str, Any] | None = None,
    cache: ResponseCache | None = None,
) -> dict[str, Any]:
    """Check cache for a matching query and return hit/miss metadata."""
    cfg = config or {}
    mode = str(cfg.get("mode", "exact_normalized"))
    store = cache or DEFAULT_CACHE
    hit, key, value = store.get(query, mode=mode)
    return {
        "hit": hit,
        "key": key,
        "value": value,
        "mode": mode,
        "when": "hit" if hit else "miss",
    }
