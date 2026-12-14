"""The MCP server must speak the protocol over stdio and return the same numbers as the library."""

import json
import subprocess
import sys

import pytest

from qtmath import mcp_server


def _session(*messages):
    lines = "\n".join(json.dumps(m) for m in messages) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "qtmath.mcp_server"],
        input=lines, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return {r["id"]: r for r in map(json.loads, proc.stdout.splitlines())}


INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "pytest", "version": "1"}}}
READY = {"jsonrpc": "2.0", "method": "notifications/initialized"}


def call(i, name, **arguments):
    return {"jsonrpc": "2.0", "id": i, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}}


def test_handshake_and_tool_list():
    out = _session(INIT, READY, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    info = out[1]["result"]
    assert info["serverInfo"]["name"] == "quant-trading-math"
    assert "tools" in info["capabilities"]
    tools = out[2]["result"]["tools"]
    names = {t["name"] for t in tools}
    assert len(tools) >= 140
    assert {"black_scholes_call", "delta", "kelly_bet_fraction", "mid_price", "bayes_rule"} <= names
    for t in tools:
        assert t["description"]
        assert t["inputSchema"]["type"] == "object"
        json.dumps(t)  # every schema must be valid JSON


def test_calls_match_the_library():
    out = _session(
        INIT, READY,
        call(2, "black_scholes_call", S=100, K=100, r=0.05, sigma=0.2, T=1),
        call(3, "kelly_bet_fraction", p=0.55),
        call(4, "round_trip_return", returns=[0.5, -0.5]),
        call(5, "mid_price", bid=99.0, ask=101.0),
    )
    value = lambda i: json.loads(out[i]["result"]["content"][0]["text"])
    assert value(2) == pytest.approx(10.4506, abs=1e-4)
    assert value(3) == pytest.approx(0.10)
    assert value(4) == pytest.approx(-0.25)
    assert value(5) == pytest.approx(100.0)
    assert not any(out[i]["result"]["isError"] for i in (2, 3, 4, 5))


def test_bad_input_is_a_tool_error_not_a_crash():
    out = _session(INIT, READY, call(2, "kelly_bet_fraction", p=1.5), call(3, "no_such_tool"),
                   {"jsonrpc": "2.0", "id": 4, "method": "ping"})
    assert out[2]["result"]["isError"] and "p must be" in out[2]["result"]["content"][0]["text"]
    assert out[3]["result"]["isError"]
    assert out[4]["result"] == {}


def test_arrays_come_back_as_lists():
    tools = mcp_server.build_tools()
    res = mcp_server.call_tool(tools, "log_returns", {"prices": [100, 110, 99]})
    assert not res["isError"]
    assert len(json.loads(res["content"][0]["text"])) == 2


def test_iterator_results_are_materialized():
    # walk_forward_splits is exposed as a tool but returns a generator.
    out = _session(INIT, READY,
                   call(2, "walk_forward_splits", n=6, train_size=3, test_size=1))
    result = out[2]["result"]
    assert not result["isError"]
    assert json.loads(result["content"][0]["text"]) == [
        [[0, 1, 2], [3]],
        [[1, 2, 3], [4]],
        [[2, 3, 4], [5]],
    ]
