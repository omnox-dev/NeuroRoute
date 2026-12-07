"""Offline repository scanner (Python AST + JS/TS regex) returning React Flow nodes & edges."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

IGNORE_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        "dist",
        "build",
        ".next",
        ".pytest_cache",
        "coverage",
        ".mypy_cache",
        ".ruff_cache",
    }
)

JS_TS_EXTENSIONS = frozenset({".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"})
HTTP_METHODS = frozenset({"get", "post", "put", "delete", "patch", "options", "head"})
MAX_FILE_BYTES = 1_048_576  # 1 MB

_EXPRESS_ROUTE_RE = re.compile(
    r"\b(?:app|router)\.(get|post|put|delete|patch)\s*\(\s*['\"`]([^'\"`]+)['\"`]",
    re.IGNORECASE,
)
_NEXT_APP_EXPORT_RE = re.compile(
    r"export\s+(?:async\s+)?function\s+(GET|POST|PUT|DELETE|PATCH)\b|"
    r"export\s+const\s+(GET|POST|PUT|DELETE|PATCH)\s*=",
)
_JS_AI_IMPORT_RE = re.compile(
    r"(?:from\s+['\"](openai|groq-sdk|@google/generative-ai|@google/genai|ollama)['\"]|"
    r"require\(\s*['\"](openai|groq-sdk|@google/generative-ai|@google/genai|ollama)['\"]\s*\))"
)
_JS_AI_CALL_RE = re.compile(
    r"\b(new\s+OpenAI|new\s+Groq|new\s+GoogleGenerativeAI|new\s+Ollama|"
    r"openai\.chat\.completions\.create|groq\.chat\.completions\.create|"
    r"getGenerativeModel|generateContent|ollama\.(?:chat|generate))\b"
)
_MODEL_KW_RE = re.compile(r"model\s*:\s*['\"`]([^'\"`]+)['\"`]")


def _iter_source_files(root: Path) -> tuple[list[Path], list[Path]]:
    py_files: list[Path] = []
    js_files: list[Path] = []
    if not root.exists() or not root.is_dir():
        return py_files, js_files

    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if entry.is_dir():
                if name not in IGNORE_DIRS and not name.startswith("."):
                    stack.append(entry)
            elif entry.is_file():
                try:
                    if entry.stat().st_size > MAX_FILE_BYTES:
                        continue
                except OSError:
                    continue
                suffix = entry.suffix.lower()
                if suffix == ".py":
                    py_files.append(entry)
                elif suffix in JS_TS_EXTENSIONS:
                    js_files.append(entry)

    py_files.sort()
    js_files.sort()
    return py_files, js_files


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _scan_python_file(path: Path, rel_path: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    routes: list[dict[str, Any]] = []
    ai_calls: list[dict[str, Any]] = []
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=rel_path)
    except (OSError, SyntaxError):
        return routes, ai_calls

    imported_providers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in {"openai", "groq", "ollama"}:
                    imported_providers.add(top)
                elif alias.name.startswith("google.generativeai") or alias.name.startswith("google.genai"):
                    imported_providers.add("google-generativeai")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in {"openai", "groq", "ollama"}:
                imported_providers.add(top)
            elif node.module.startswith("google.generativeai") or node.module.startswith("google.genai"):
                imported_providers.add("google-generativeai")

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
                    continue
                method_attr = dec.func.attr.lower()
                if method_attr not in HTTP_METHODS and method_attr not in {"api_route", "route"}:
                    continue
                route_path = _const_str(dec.args[0]) if dec.args else None
                if route_path is None:
                    for kw in dec.keywords:
                        if kw.arg == "path":
                            route_path = _const_str(kw.value)
                            break
                if route_path is None:
                    continue
                http_method = method_attr.upper() if method_attr in HTTP_METHODS else "ANY"
                routes.append(
                    {
                        "framework": "fastapi",
                        "method": http_method,
                        "path": route_path,
                        "handler": node.name,
                        "file": rel_path,
                        "line": dec.lineno,
                    }
                )

        if isinstance(node, ast.Call):
            call_name = _dotted_name(node.func)
            lower_call = call_name.lower()
            model_name: str | None = None
            for kw in node.keywords:
                if kw.arg in {"model", "model_name"}:
                    model_name = _const_str(kw.value)
                    break

            provider: str | None = None
            if "groq" in lower_call or (
                "chat.completions.create" in lower_call and "groq" in imported_providers and "openai" not in imported_providers
            ):
                provider = "groq"
            elif "openai" in lower_call or (
                ("chat.completions.create" in lower_call or "responses.create" in lower_call)
                and "openai" in imported_providers
            ):
                provider = "openai"
            elif "generativemodel" in lower_call or "generate_content" in lower_call:
                provider = "google-generativeai"
            elif lower_call.startswith("ollama.") or ("ollama" in imported_providers and lower_call in {"chat", "generate"}):
                provider = "ollama"

            if provider is not None:
                ai_calls.append(
                    {
                        "provider": provider,
                        "sdk": provider,
                        "call": call_name,
                        "model": model_name,
                        "file": rel_path,
                        "line": node.lineno,
                    }
                )

    return routes, ai_calls


def _infer_next_route_path(rel_path: str) -> str | None:
    norm = rel_path.replace("\\", "/")
    if (norm.startswith("app/") or "/app/" in norm) and norm.rsplit("/", 1)[-1].startswith("route."):
        sub = norm[4:] if norm.startswith("app/") else norm.split("/app/", 1)[1]
        sub_dir = sub.rsplit("/", 1)[0] if "/" in sub else ""
        return f"/{sub_dir}" if sub_dir else "/"
    if norm.startswith("pages/api/") or "/pages/api/" in norm:
        sub = norm[10:] if norm.startswith("pages/api/") else norm.split("/pages/api/", 1)[1]
        stem = sub.rsplit(".", 1)[0]
        if stem.endswith("/index"):
            stem = stem[:-6]
        return f"/api/{stem}" if stem else "/api"
    return None


def _scan_js_ts_file(path: Path, rel_path: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    routes: list[dict[str, Any]] = []
    ai_calls: list[dict[str, Any]] = []
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return routes, ai_calls

    for match in _EXPRESS_ROUTE_RE.finditer(source):
        line_no = source[: match.start()].count("\n") + 1
        routes.append(
            {
                "framework": "express",
                "method": match.group(1).upper(),
                "path": match.group(2),
                "handler": "express_handler",
                "file": rel_path,
                "line": line_no,
            }
        )

    next_path = _infer_next_route_path(rel_path)
    if next_path is not None:
        norm = rel_path.replace("\\", "/")
        if norm.startswith("pages/api/") or "/pages/api/" in norm:
            routes.append(
                {
                    "framework": "nextjs",
                    "method": "ANY",
                    "path": next_path,
                    "handler": "pages_api_handler",
                    "file": rel_path,
                    "line": 1,
                }
            )
        else:
            for match in _NEXT_APP_EXPORT_RE.finditer(source):
                method = match.group(1) or match.group(2)
                line_no = source[: match.start()].count("\n") + 1
                routes.append(
                    {
                        "framework": "nextjs",
                        "method": method,
                        "path": next_path,
                        "handler": method,
                        "file": rel_path,
                        "line": line_no,
                    }
                )

    pkg_to_provider = {
        "openai": "openai",
        "groq-sdk": "groq",
        "@google/generative-ai": "google-generativeai",
        "@google/genai": "google-generativeai",
        "ollama": "ollama",
    }
    imported_providers: set[str] = set()
    for match in _JS_AI_IMPORT_RE.finditer(source):
        pkg = match.group(1) or match.group(2)
        if pkg in pkg_to_provider:
            imported_providers.add(pkg_to_provider[pkg])

    for match in _JS_AI_CALL_RE.finditer(source):
        call_text = match.group(1)
        lower_call = call_text.lower()
        line_no = source[: match.start()].count("\n") + 1
        snippet = source[match.start() : match.start() + 240]
        model_match = _MODEL_KW_RE.search(snippet)
        model_name = model_match.group(1) if model_match else None

        if "openai" in lower_call:
            provider = "openai"
        elif "groq" in lower_call:
            provider = "groq"
        elif "generative" in lower_call or "generatecontent" in lower_call:
            provider = "google-generativeai"
        elif "ollama" in lower_call:
            provider = "ollama"
        else:
            provider = next(iter(imported_providers), "unknown")

        ai_calls.append(
            {
                "provider": provider,
                "sdk": provider,
                "call": call_text,
                "model": model_name,
                "file": rel_path,
                "line": line_no,
            }
        )

    return routes, ai_calls


def _build_react_flow_graph(
    routes: list[dict[str, Any]],
    ai_calls: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    # NeuroRoute core filter chain
    filter_nodes = [
        {
            "id": "nr_cache_1",
            "type": "traceNode",
            "position": {"x": 320, "y": 40},
            "data": {
                "label": "Exact/Norm Cache",
                "sublabel": "cache_1 • <1 ms",
                "path": "CACHE",
                "kind": "filter",
                "status": "idle",
            },
        },
        {
            "id": "nr_guard_1",
            "type": "traceNode",
            "position": {"x": 320, "y": 150},
            "data": {
                "label": "Guardrail",
                "sublabel": "Injection & PII check",
                "path": "A",
                "kind": "filter",
                "status": "idle",
            },
        },
        {
            "id": "nr_tier0_1",
            "type": "traceNode",
            "position": {"x": 320, "y": 260},
            "data": {
                "label": "Tier 0 Classifier",
                "sublabel": "Pure NumPy (<15 ms)",
                "path": "A",
                "kind": "classifier",
                "status": "idle",
            },
        },
    ]
    nodes.extend(filter_nodes)

    edges.append({"id": "e_cache_guard", "source": "nr_cache_1", "target": "nr_guard_1", "label": "miss"})
    edges.append({"id": "e_guard_tier0", "source": "nr_guard_1", "target": "nr_tier0_1", "label": "pass"})

    # Detected route nodes on the left
    if routes:
        for idx, route in enumerate(routes[:20]):
            node_id = f"route_{idx}"
            nodes.append(
                {
                    "id": node_id,
                    "type": "traceNode",
                    "position": {"x": 40, "y": 40 + idx * 100},
                    "data": {
                        "label": f"{route['method']} {route['path']}",
                        "sublabel": f"{route['framework']} • {route['file']}:{route['line']}",
                        "path": "A",
                        "kind": "route",
                        "status": "idle",
                        "route": route,
                    },
                }
            )
            edges.append(
                {
                    "id": f"e_{node_id}_cache",
                    "source": node_id,
                    "target": "nr_cache_1",
                    "label": "intercept",
                    "animated": True,
                }
            )
    else:
        nodes.append(
            {
                "id": "route_default",
                "type": "traceNode",
                "position": {"x": 40, "y": 40},
                "data": {
                    "label": "POST /v1/chat/completions",
                    "sublabel": "default proxy entry",
                    "path": "A",
                    "kind": "route",
                    "status": "idle",
                },
            }
        )
        edges.append(
            {
                "id": "e_route_default_cache",
                "source": "route_default",
                "target": "nr_cache_1",
                "label": "intercept",
                "animated": True,
            }
        )

    # Detected AI SDK nodes on the right, or default NeuroRoute paths
    if ai_calls:
        for idx, call in enumerate(ai_calls[:20]):
            node_id = f"ai_{idx}"
            model_label = call["model"] or call["call"]
            path_tag = "C" if call["provider"] == "google-generativeai" else "B" if call["provider"] == "openai" else "A"
            nodes.append(
                {
                    "id": node_id,
                    "type": "traceNode",
                    "position": {"x": 620, "y": 40 + idx * 100},
                    "data": {
                        "label": f"{call['provider']}",
                        "sublabel": f"{model_label} • {call['file']}:{call['line']}",
                        "path": path_tag,
                        "kind": "ai_sdk",
                        "status": "idle",
                        "ai_call": call,
                    },
                }
            )
            edges.append(
                {
                    "id": f"e_tier0_{node_id}",
                    "source": "nr_tier0_1",
                    "target": node_id,
                    "label": f"path_{path_tag.lower()}",
                }
            )
    else:
        for idx, (pid, label, sub) in enumerate(
            [
                ("A", "Path A • Small LLM", "llama-3.1-8b-instant"),
                ("B", "Path B • RAG + Large", "BM25 + llama-3.3-70b"),
                ("C", "Path C • Tool + Verify", "AST + Gemini verifier"),
            ]
        ):
            node_id = f"nr_path_{pid.lower()}"
            nodes.append(
                {
                    "id": node_id,
                    "type": "traceNode",
                    "position": {"x": 620, "y": 40 + idx * 110},
                    "data": {
                        "label": label,
                        "sublabel": sub,
                        "path": pid,
                        "kind": "path",
                        "status": "idle",
                    },
                }
            )
            edges.append(
                {
                    "id": f"e_tier0_{node_id}",
                    "source": "nr_tier0_1",
                    "target": node_id,
                    "label": f"path_{pid.lower()}",
                }
            )

    return nodes, edges


def scan_directory(root_path: str | Path) -> dict[str, Any]:
    """Offline scan of a local directory for routes and AI SDK calls (zero network/LLM)."""
    root = Path(root_path).resolve()
    py_files, js_files = _iter_source_files(root)

    all_routes: list[dict[str, Any]] = []
    all_ai_calls: list[dict[str, Any]] = []

    for py_file in py_files:
        rel = str(py_file.relative_to(root)).replace("\\", "/")
        routes, ai_calls = _scan_python_file(py_file, rel)
        all_routes.extend(routes)
        all_ai_calls.extend(ai_calls)

    for js_file in js_files:
        rel = str(js_file.relative_to(root)).replace("\\", "/")
        routes, ai_calls = _scan_js_ts_file(js_file, rel)
        all_routes.extend(routes)
        all_ai_calls.extend(ai_calls)

    for idx, r in enumerate(all_routes):
        r["id"] = f"route_{idx}"
    for idx, c in enumerate(all_ai_calls):
        c["id"] = f"ai_{idx}"

    nodes, edges = _build_react_flow_graph(all_routes, all_ai_calls)

    return {
        "root": str(root),
        "files_scanned": len(py_files) + len(js_files),
        "routes": all_routes,
        "ai_calls": all_ai_calls,
        "nodes": nodes,
        "edges": edges,
        "summary": {
            "route_count": len(all_routes),
            "ai_call_count": len(all_ai_calls),
            "frameworks": sorted({r["framework"] for r in all_routes}),
            "providers": sorted({c["provider"] for c in all_ai_calls}),
        },
    }


def scan_repo(root_path: str | Path) -> dict[str, Any]:
    """Alias for scan_directory."""
    return scan_directory(root_path)
