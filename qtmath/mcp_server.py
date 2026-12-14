"""MCP server: lets Claude, Cursor or any MCP client call qtmath's tested functions.

Run it with ``qtmath-mcp`` (or ``python -m qtmath.mcp_server``). It speaks the
Model Context Protocol over stdio and has no dependencies beyond qtmath itself.

Every public function from the ten level modules (and ``check_strategy``) becomes one tool. The tool's
description is the function's docstring, and its input schema comes from the
signature, so the AI sees the same formula, units and examples a human does.
Functions that take a Python callable (``gradient_descent``, ``jensen_gap``)
cannot be sent as JSON and are left out.
"""

from __future__ import annotations

import inspect
import json
import math
import re
import sys
import traceback
from collections.abc import Iterator
from typing import Any, Callable

import numpy as np

from . import (
    check,
    level01_probability,
    level02_statistics,
    level03_linear_algebra,
    level04_calculus_optimization,
    level05_time_series,
    level06_stochastic_calculus,
    level07_derivatives,
    level08_portfolio_risk,
    level09_microstructure,
    level10_research_ml,
)

PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "quant-trading-math"
SERVER_VERSION = "1.2.0"

LEVELS = [
    (1, "Probability", level01_probability),
    (2, "Statistics", level02_statistics),
    (3, "Linear algebra", level03_linear_algebra),
    (4, "Calculus and optimization", level04_calculus_optimization),
    (5, "Time series", level05_time_series),
    (6, "Stochastic calculus", level06_stochastic_calculus),
    (7, "Derivatives", level07_derivatives),
    (8, "Portfolio and risk", level08_portfolio_risk),
    (9, "Microstructure and execution", level09_microstructure),
    (10, "Research and ML", level10_research_ml),
    (11, "Check my strategy", check),
]


# ---------------------------------------------------------------- schemas

def _schema_for(annotation: Any) -> dict:
    text = annotation if isinstance(annotation, str) else getattr(annotation, "__name__", str(annotation))
    text = text.replace("typing.", "")
    optional = "None" in text or text.startswith("Optional")
    core = re.sub(r"Optional\[(.*)\]", r"\1", text).replace("| None", "").strip()
    if core in ("float",):
        schema: dict = {"type": "number"}
    elif core in ("int",):
        schema = {"type": "integer"}
    elif core in ("str",):
        schema = {"type": "string"}
    elif core in ("bool",):
        schema = {"type": "boolean"}
    elif core.startswith("Sequence") or core == "ArrayLike":
        schema = {"type": "array", "description": "List of numbers (nested lists for a matrix)."}
    else:
        # Unannotated: a number, a list of numbers or a matrix. Leave the type open.
        schema = {"description": "A number, or a list of numbers for many values at once."}
    if optional and "type" in schema:
        schema = {"anyOf": [schema, {"type": "null"}]}
    return schema


def _arg_docs(doc: str) -> dict[str, str]:
    """Pull 'name: text' lines out of a Google-style Args: section."""
    out: dict[str, str] = {}
    m = re.search(r"\n\s*Args:\s*\n(.*?)(\n\s*\n\s*[A-Z][a-z]+:|\n\s*>>>|\Z)", doc, re.S)
    if not m:
        return out
    current = None
    for line in m.group(1).splitlines():
        hit = re.match(r"\s{4,}(\*?\w+)\s*(\([^)]*\))?:\s*(.*)", line)
        if hit and len(line) - len(line.lstrip()) <= 8:
            current = hit.group(1).lstrip("*")
            out[current] = hit.group(3).strip()
        elif current and line.strip():
            out[current] += " " + line.strip()
    return out


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _accepts_callable(fn: Callable) -> bool:
    for p in inspect.signature(fn).parameters.values():
        if "Callable" in str(p.annotation):
            return True
    return False


def build_tools() -> dict[str, dict]:
    """Return {tool name: {"fn", "tool"}} for every exposable qtmath function."""
    tools: dict[str, dict] = {}
    for number, title, module in LEVELS:
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("_") or fn.__module__ != module.__name__ or _accepts_callable(fn) or name == "main":
                continue
            doc = inspect.getdoc(fn) or ""
            docs = _arg_docs("\n" + (fn.__doc__ or ""))
            props: dict[str, dict] = {}
            required: list[str] = []
            varargs = None
            for p in inspect.signature(fn).parameters.values():
                if p.kind == p.VAR_POSITIONAL:
                    varargs = p.name
                    props[p.name] = {"type": "array", "items": {"type": "number"},
                                     "description": docs.get(p.name, "List of values.")}
                    required.append(p.name)
                    continue
                schema = dict(_schema_for(p.annotation))
                if p.name in docs:
                    schema["description"] = docs[p.name]
                elif "description" not in schema:
                    schema["description"] = "See the formula in the tool description."
                if p.default is p.empty:
                    required.append(p.name)
                else:
                    schema["default"] = _json_default(p.default)
                props[p.name] = schema
            tools[name] = {
                "fn": fn,
                "varargs": varargs,
                "tool": {
                    "name": name,
                    "title": f"L{number} {title}: {name}",
                    "description": f"[Level {number} · {title}] {doc}".strip(),
                    "inputSchema": {"type": "object", "properties": props, "required": required},
                },
            }
    return tools


# ---------------------------------------------------------------- results

def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, Iterator):
        return to_jsonable(list(value))
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else str(f)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "_asdict"):
        return to_jsonable(value._asdict())
    if hasattr(value, "__dataclass_fields__"):
        return to_jsonable({k: getattr(value, k) for k in value.__dataclass_fields__})
    return value


def call_tool(tools: dict, name: str, arguments: dict | None) -> dict:
    entry = tools.get(name)
    if entry is None:
        return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}
    args = dict(arguments or {})
    try:
        if entry["varargs"]:
            values = args.pop(entry["varargs"], [])
            result = entry["fn"](*values, **args)
        else:
            result = entry["fn"](**args)
    except Exception as exc:  # the AI should see the reason and retry with fixed inputs
        return {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True}
    payload = to_jsonable(result)
    text = json.dumps(payload) if not isinstance(payload, str) else payload
    out: dict = {"content": [{"type": "text", "text": text}], "isError": False}
    out["structuredContent"] = payload if isinstance(payload, dict) else {"result": payload}
    return out


# ---------------------------------------------------------------- protocol

INSTRUCTIONS = (
    "Tested quant-trading math from github.com/51bodila/quant-trading-math. "
    "When a question needs a number (option price, greeks, Kelly size, Sharpe t-stat, VaR, "
    "half-life, market impact...), call the matching tool instead of computing it in your head, "
    "then explain the result. Inputs are plain numbers or lists; volatilities and rates are decimals "
    "(0.2 = 20%), time is in years unless the tool says otherwise."
)


def handle(tools: dict, msg: dict) -> dict | None:
    method = msg.get("method")
    mid = msg.get("id")
    if mid is None:  # notification, e.g. notifications/initialized
        return None
    if method == "initialize":
        asked = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL_VERSION
        result = {
            "protocolVersion": asked,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": INSTRUCTIONS,
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [t["tool"] for t in tools.values()]}
    elif method == "tools/call":
        params = msg.get("params") or {}
        result = call_tool(tools, params.get("name", ""), params.get("arguments"))
    elif method in ("resources/list", "prompts/list"):
        result = {method.split("/")[0]: []}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def serve(stdin=None, stdout=None) -> None:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    tools = build_tools()
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            try:
                reply = handle(tools, msg)
            except Exception:
                reply = {"jsonrpc": "2.0", "id": msg.get("id"),
                         "error": {"code": -32603, "message": traceback.format_exc(limit=2)}}
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()


def main() -> None:
    serve()


if __name__ == "__main__":
    main()
