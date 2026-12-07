"""NeuroRoute CLI entrypoints (`neuroroute studio` and `neuroroute serve`)."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Sequence

_BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if _BACKEND_DIR.exists() and str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `neuroroute studio` and `neuroroute serve`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    graph_path = Path(args.graph)
    if graph_path.exists():
        os.environ["NEUROROUTE_GRAPH_PATH"] = str(graph_path.resolve())

    import uvicorn
    from app.main import get_or_create_local_token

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
