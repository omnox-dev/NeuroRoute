"""Safe restricted Python AST arithmetic/expression evaluator node."""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_CMP_OPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_MAX_EXPONENT = 1000
_MATH_FUNC_PREFIX = r"(?:\b(?:sqrt|sin|cos|tan|log10|log|exp|floor|ceil|abs|round|min|max|pow|sum)\s*\()"
_MATH_EXPR_RE = re.compile(
    rf"(?:{_MATH_FUNC_PREFIX}|[\(\d])"
    r"[0-9\.\s\(\)\+\-\*/%,eEpiPI]*"
    r"(?:\*\*|[\+\-\*/%])"
    r"[0-9\.\s\(\)\+\-\*/%,a-zA-Z_]*"
)


class UnsafeExpressionError(ValueError):
    """Raised when an expression contains disallowed AST nodes or operations."""


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return node.value
        raise UnsafeExpressionError(f"Disallowed constant type: {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise UnsafeExpressionError(f"Unknown or disallowed identifier: {node.id}")

    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval_node(elt) for elt in node.elts]

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise UnsafeExpressionError(f"Disallowed unary operator: {type(node.op).__name__}")
        return op(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise UnsafeExpressionError(f"Disallowed binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > _MAX_EXPONENT:
            raise UnsafeExpressionError(f"Exponent exceeds safe limit ({_MAX_EXPONENT})")
        return op(left, right)

    if isinstance(node, ast.BoolOp):
        values = [_eval_node(v) for v in node.values]
        if isinstance(node.op, ast.And):
            return all(values)
        if isinstance(node.op, ast.Or):
            return any(values)
        raise UnsafeExpressionError(f"Disallowed boolean operator: {type(node.op).__name__}")

    if isinstance(node, ast.Compare):
        left = _eval_node(node.left)
        for op_node, comp in zip(node.ops, node.comparators):
            op = _CMP_OPS.get(type(op_node))
            if op is None:
                raise UnsafeExpressionError(f"Disallowed comparison: {type(op_node).__name__}")
            right = _eval_node(comp)
            if not op(left, right):
                return False
            left = right
        return True

    if isinstance(node, ast.IfExp):
        cond = _eval_node(node.test)
        return _eval_node(node.body) if cond else _eval_node(node.orelse)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise UnsafeExpressionError("Disallowed function call")
        if node.keywords:
            raise UnsafeExpressionError("Keyword arguments are not allowed")
        fn = _SAFE_FUNCS[node.func.id]
        args = [_eval_node(arg) for arg in node.args]
        return fn(*args)

    raise UnsafeExpressionError(f"Disallowed AST node: {type(node).__name__}")


def safe_eval_expr(expr: str) -> Any:
    """Safely evaluate a restricted Python arithmetic/boolean expression."""
    cleaned = expr.strip()
    if not cleaned:
        raise UnsafeExpressionError("Empty expression")
    tree = ast.parse(cleaned, mode="eval")
    return _eval_node(tree)


def extract_math_expression(query: str) -> str | None:
    """Best-effort extraction of an arithmetic expression from a natural language query."""
    stripped = query.strip()
    if not stripped:
        return None
    # Try direct parse first in case the query itself is an expression.
    try:
        safe_eval_expr(stripped)
        return stripped
    except Exception:
        pass

    for match in _MATH_EXPR_RE.finditer(stripped):
        candidate = match.group(0).strip().rstrip(".,;:!?")
        while candidate:
            try:
                safe_eval_expr(candidate)
                return candidate
            except Exception:
                if candidate.endswith(")") and candidate.count(")") > candidate.count("("):
                    candidate = candidate[:-1].strip()
                else:
                    break
    return None


async def run_tools(
    query: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run restricted AST math evaluation on an expression extracted from the query."""
    cfg = config or {}
    expr = cfg.get("expression") or extract_math_expression(query)
    if not expr:
        return {
            "ok": False,
            "expression": None,
            "result": None,
            "error": "No valid arithmetic expression found",
            "when": "always",
        }

    try:
        result = safe_eval_expr(str(expr))
        return {
            "ok": True,
            "expression": str(expr),
            "result": result,
            "error": None,
            "when": "always",
        }
    except Exception as exc:
        return {
            "ok": False,
            "expression": str(expr),
            "result": None,
            "error": str(exc),
            "when": "always",
        }
