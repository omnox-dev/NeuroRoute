"""NeuroRoute CLI entrypoints (`neuroroute studio` and `neuroroute serve`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Sequence

for _candidate in (
    Path.cwd() / "backend",
    Path.cwd() / "studio" / "backend",
    Path(__file__).resolve().parents[2] / "studio" / "backend",
    Path(__file__).resolve().parent.parent / "backend",
):
    if _candidate.exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `neuroroute`."""
    parser = argparse.ArgumentParser(
        prog="neuroroute",
        description="Privacy-First Visual AI Routing Middleware & SDK",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name, help_text in (
        ("studio", "Start local FastAPI server + Studio UI and open browser"),
        ("serve", "Start headless NeuroRoute proxy sidecar"),
    ):
        p = sub.add_parser(cmd_name, help=help_text)
        p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
        p.add_argument("--port", type=int, default=4000, help="Bind port (default: 4000)")
        p.add_argument(
            "--graph",
            default="neuroroute.graph.json",
            help="Path to neuroroute.graph.json",
        )
        if cmd_name == "studio":
            p.add_argument(
                "--no-browser",
                action="store_true",
                help="Do not automatically open the browser",
            )

    p_classify = sub.add_parser("classify", help="Run local Tier 0 classification on a query")
    p_classify.add_argument("query", help="Prompt text to classify")
    p_classify.add_argument("--graph", default="neuroroute.graph.json", help="Path to neuroroute.graph.json")

    p_run = sub.add_parser("run", help="Route and execute a query in-process via the SDK")
    p_run.add_argument("query", help="Prompt text to route")
    p_run.add_argument("--pipeline", default="auto", help="Pipeline name (default: auto)")
    p_run.add_argument("--graph", default="neuroroute.graph.json", help="Path to neuroroute.graph.json")
    p_run.add_argument("--no-persist", action="store_true", help="Do not persist trace to SQLite")

    p_scan = sub.add_parser("scan", help="Scan a repository for AI SDK calls and frameworks")
    p_scan.add_argument("path", nargs="?", default=".", help="Repository path to scan (default: .)")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `neuroroute`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "classify":
        from neuroroute import NeuroRoute

        nr = NeuroRoute(graph_path=args.graph)
        print(json.dumps(nr.classify(args.query).model_dump(), indent=2))
        return 0

    if args.command == "run":
        from neuroroute import NeuroRoute

        nr = NeuroRoute(graph_path=args.graph)
        resp = nr.run(args.query, pipeline=args.pipeline, persist=not args.no_persist)
        print(json.dumps(resp.model_dump(), indent=2))
        return 0

    if args.command == "scan":
        from neuroroute import NeuroRoute

        nr = NeuroRoute()
        print(json.dumps(nr.scan(args.path), indent=2))
        return 0

    graph_path = Path(args.graph)
    if graph_path.exists():
        os.environ["NEUROROUTE_GRAPH_PATH"] = str(graph_path.resolve())

    import uvicorn
    try:
        from app.main import get_or_create_local_token
    except ModuleNotFoundError:
        print(
            "Studio server ('app.main') not found. Run from the studio/ directory or install neuroroute-studio."
        )
        return 1

    token = get_or_create_local_token()
    url = f"http://{args.host}:{args.port}"
    print(f"NeuroRoute ({args.command}) listening on {url}")
    print(f"Local Bearer Token (~/.neuroroute/config.json): {token}")

    if args.command == "studio" and not getattr(args, "no_browser", False):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run("app.main:app", host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
