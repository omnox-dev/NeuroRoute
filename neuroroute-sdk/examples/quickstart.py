"""Quickstart examples for integrating NeuroRoute into an external AI application."""

from __future__ import annotations

import asyncio
from neuroroute import NeuroRoute


def router_only_example(user_query: str) -> None:
    """Pattern A: Use NeuroRoute purely as a <1 ms decision layer over your app's own LLM paths."""
    nr = NeuroRoute()
    decision = nr.classify(user_query)
    print(f"[Tier 0] path={decision.recommended_path} conf={decision.confidence:.2f}")

    if decision.recommended_path == "path_a":
        print("-> Dispatching to your app's fast/cheap LLM path")
    elif decision.recommended_path == "path_b":
        print("-> Dispatching to your app's RAG / retrieval LLM path")
    else:
        print("-> Dispatching to your app's reasoning / tool / verifier LLM path")


def managed_run_example(user_query: str) -> None:
    """Pattern B: Let NeuroRoute execute the full DAG (cache, guardrails, retrieve, tools, LLM, verify)."""
    nr = NeuroRoute()
    response = nr.run(user_query, pipeline="auto")
    print(f"[Run] path={response.path_taken} cost=${response.total_cost_usd:.6f}")
    print(f"Answer: {response.answer}")


async def streaming_example(user_query: str) -> None:
    """Pattern C: Stream in-process routing events without running an HTTP sidecar."""
    nr = NeuroRoute()
    async for event_type, payload in nr.astream(user_query, pipeline="auto"):
        print(f"[Stream] {event_type}: {payload}")


if __name__ == "__main__":
    router_only_example("What is the capital of Switzerland?")
    router_only_example("According to refund_policy_v2.md, how many days for a full refund?")
    router_only_example("Compute (2**18 - 1) % 997.")
