"""Telemetry decorator, YAML pricing cost math, and SQLite trace store."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, TypeVar

import yaml

from .schema import TraceRecord, TraceStep, resolve_bundled_asset

_DEFAULT_PRICES_PATH = resolve_bundled_asset(
    Path(__file__).resolve().parents[1] / "prices.yaml",
    "prices.yaml",
)
_DEFAULT_DB_PATH = Path.home() / ".neuroroute" / "traces.db"

_trace_steps_var: contextvars.ContextVar[list[TraceStep] | None] = contextvars.ContextVar(
    "neuroroute_trace_steps",
    default=None,
)

F = TypeVar("F", bound=Callable[..., Awaitable[Any]])


def load_prices(prices_path: Path | str | None = None) -> dict[str, Any]:
    """Load provider token prices from prices.yaml."""
    env_path = os.environ.get("NEUROROUTE_PRICES_PATH")
    path = Path(prices_path or env_path or _DEFAULT_PRICES_PATH)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data if isinstance(data, dict) else {}


def compute_cost_usd(
    provider: str | None,
    model: str | None,
    tokens_in: int = 0,
    tokens_out: int = 0,
    prices: dict[str, Any] | None = None,
) -> float:
    """Compute USD cost for a single LLM call using prices.yaml."""
    if not provider or not model or (tokens_in <= 0 and tokens_out <= 0):
        return 0.0
    table = prices if prices is not None else load_prices()
    providers = table.get("providers") or {}
    prov_models = providers.get(provider.lower()) or {}
    rate = prov_models.get(model)
    if not isinstance(rate, dict):
        return 0.0
    in_rate = float(rate.get("input_per_1m") or 0.0)
    out_rate = float(rate.get("output_per_1m") or 0.0)
    cost = (max(0, tokens_in) * in_rate + max(0, tokens_out) * out_rate) / 1_000_000.0
    return round(cost, 8)


def trace_context(steps: list[TraceStep]) -> contextvars.Token[list[TraceStep] | None]:
    """Bind a TraceStep list to the current async context."""
    return _trace_steps_var.set(steps)


def reset_trace_context(token: contextvars.Token[list[TraceStep] | None]) -> None:
    """Reset the active TraceStep list in the current async context."""
    _trace_steps_var.reset(token)


def get_current_trace_steps() -> list[TraceStep] | None:
    """Return the active TraceStep list if inside a traced execution context."""
    return _trace_steps_var.get()


def traced(
    node_id: str | None = None,
    node_type: str = "",
) -> Callable[[F], F]:
    """Async decorator recording start_ms, end_ms, tokens, cost_usd, and status."""

    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            resolved_node_id = str(kwargs.get("node_id") or node_id or func.__name__)
            resolved_node_type = str(kwargs.get("node_type") or node_type or "")
            start_ms = time.time() * 1000.0
            t0 = time.perf_counter()
            status = "ok"
            result: Any = None
            try:
                result = await func(*args, **kwargs)
                return result
            except Exception:
                status = "error"
                raise
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                end_ms = start_ms + elapsed_ms
                res_dict = result if isinstance(result, dict) else {}
                tokens_in = int(res_dict.get("tokens_in") or 0)
                tokens_out = int(res_dict.get("tokens_out") or 0)
                provider = res_dict.get("provider")
                model = res_dict.get("model")
                wasted = bool(res_dict.get("wasted", False))
                cost_usd = compute_cost_usd(provider, model, tokens_in, tokens_out)

                step = TraceStep(
                    node_id=resolved_node_id,
                    node_type=resolved_node_type,
                    status=status,
                    start_ms=round(start_ms, 3),
                    end_ms=round(end_ms, 3),
                    latency_ms=round(elapsed_ms, 3),
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=cost_usd,
                    provider=provider,
                    model=model,
                    wasted=wasted,
                    metadata={
                        k: v
                        for k, v in res_dict.items()
                        if k not in {"answer", "text", "samples", "documents", "context", "raw_usage"}
                        and isinstance(v, (str, int, float, bool, list))
                    },
                )
                steps = _trace_steps_var.get()
                if steps is not None:
                    steps.append(step)
                if isinstance(result, dict):
                    result.setdefault("_trace_step", step.model_dump())

        return wrapper  # type: ignore[return-value]

    return decorator


class TraceStore:
    """SQLite persistence store for TraceRecord objects."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        env_db = os.environ.get("NEUROROUTE_TRACES_DB")
        self.db_path = Path(db_path or env_db or _DEFAULT_DB_PATH)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS traces (
                        trace_id TEXT PRIMARY KEY,
                        pipeline TEXT NOT NULL,
                        query TEXT NOT NULL,
                        path_taken TEXT NOT NULL,
                        final_model TEXT,
                        answer TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        escalations INTEGER NOT NULL,
                        hops INTEGER NOT NULL,
                        total_tokens_in INTEGER NOT NULL,
                        total_tokens_out INTEGER NOT NULL,
                        total_cost_usd REAL NOT NULL,
                        wasted_cost_usd REAL NOT NULL,
                        total_latency_ms REAL NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        record_json TEXT NOT NULL
                    )
                    """
                )

    def save_trace(self, record: TraceRecord) -> None:
        created_at = record.created_at or datetime.now(timezone.utc).isoformat()
        payload = record.model_copy(update={"created_at": created_at})
        record_json = payload.model_dump_json()
        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO traces (
                        trace_id, pipeline, query, path_taken, final_model, answer,
                        confidence, escalations, hops, total_tokens_in, total_tokens_out,
                        total_cost_usd, wasted_cost_usd, total_latency_ms, status,
                        created_at, record_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload.trace_id,
                        payload.pipeline,
                        payload.query,
                        payload.path_taken,
                        payload.final_model,
                        payload.answer,
                        payload.confidence,
                        payload.escalations,
                        payload.hops,
                        payload.total_tokens_in,
                        payload.total_tokens_out,
                        payload.total_cost_usd,
                        payload.wasted_cost_usd,
                        payload.total_latency_ms,
                        payload.status,
                        created_at,
                        record_json,
                    ),
                )

    def get_trace(self, trace_id: str) -> TraceRecord | None:
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT record_json FROM traces WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
        if not row:
            return None
        return TraceRecord.model_validate(json.loads(row[0]))

    def list_traces(self, limit: int = 50) -> list[TraceRecord]:
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT record_json FROM traces ORDER BY created_at DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [TraceRecord.model_validate(json.loads(r[0])) for r in rows]


DEFAULT_TRACE_STORE = TraceStore()
