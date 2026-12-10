"""check_strategy must give honest verdicts, reuse the level modules and work via CLI and MCP."""

import json
import subprocess
import sys

import numpy as np
import pytest

from qtmath import check, mcp_server
from qtmath.check import check_strategy
from qtmath.level08_portfolio_risk import sharpe_ratio


def _noise(n=500, seed=1):
    r = np.random.default_rng(seed).normal(0, 0.01, n)
    return r - r.mean()  # exactly zero mean


def _drift(n=1500, seed=2):
    return np.random.default_rng(seed).normal(0.002, 0.01, n)  # SR ~ 3


def test_zero_mean_noise_has_no_edge():
    res = check_strategy(_noise())
    assert res["verdict"] == "no evidence of edge"
    assert abs(res["sharpe"]) < 1e-9
    assert res["min_track_record"] is None or res["min_track_record"] > 1e9
    assert any("not significant" in x for x in res["reasons"])


def test_strong_drift_is_real():
    res = check_strategy(_drift())
    assert res["verdict"] == "edge looks real"
    assert res["sharpe_p"] < 0.01 and res["psr"] > 0.99
    assert res["dsr"] is None
    assert "proof" not in " ".join(res["reasons"]).lower().replace("not proof", "")


def test_many_trials_downgrades_same_sharpe():
    r = np.random.default_rng(3).normal(0.0006, 0.01, 756)  # SR ~ 0.95, 3 years
    one = check_strategy(r)
    many = check_strategy(r, n_trials=100)
    assert one["verdict"] == "edge looks real"
    assert many["verdict"] != "edge looks real"
    assert many["dsr"] < one["psr"]
    assert many["sharpe"] == one["sharpe"]
    assert many["min_track_record"] is None or many["min_track_record"] > one["min_track_record"]


def test_drawdown_stats_and_year_format():
    assert check._drawdown_stats(np.array([0.1, -0.2, 0.05])) == (0.19999999999999996, 2)
    assert check._drawdown_stats(np.array([0.01, 0.01, 0.01])) == (0.0, 0)
    assert check._drawdown_stats(np.zeros(3)) == (0.0, 0)
    assert check._drawdown_stats(np.array([-0.5])) == (0.5, 1)
    assert check._years(252, 252) == "1.0 years"
    assert check._years(126, 252) == "126 periods"
    assert check._years(1008, 252) == "4.0 years"


def test_min_track_record_length_edges():
    assert round(check.min_track_record_length(0.1, 0.0)) == 273
    assert check.min_track_record_length(0.0, 0.0) is None
    assert check.min_track_record_length(0.05, 0.1) is None


def test_matches_level_modules():
    r = _drift()
    res = check_strategy(r)
    assert res["sharpe"] == pytest.approx(sharpe_ratio(r) * np.sqrt(252))
    assert res["kelly_full"] == pytest.approx(res["ann_return"] / res["ann_vol"] ** 2)
    assert res["kelly_half"] == pytest.approx(res["kelly_full"] / 2)


def test_drawdown_hand_series():
    # equity: 1, 1.1, 0.99, 0.9405, 0.99977, 1.2097 (new peak at period 5):
    # under water at periods 2, 3, 4 -> longest = 3; the rest is flat or up
    r = [0.1, -0.1, -0.05, 0.063, 0.21] + [0.0] * 6 + [0.01] * 4
    res = check_strategy(r)
    assert res["max_drawdown"] == pytest.approx(1 - 0.9405 / 1.1)
    assert res["longest_drawdown_periods"] == 3
    # never recovers: the last stretch counts
    assert check_strategy([0.1] + [-0.01] * 11)["longest_drawdown_periods"] == 11


def test_var_es_ordering_and_validation():
    res = check_strategy(_drift())
    assert res["es_historical"] >= res["var_historical"] > 0
    assert res["es_parametric"] >= res["var_parametric"] > 0
    for bad in ([0.01] * 5, [0.01] * 9 + [float("nan")], [0.01] * 9 + [-1.0]):
        with pytest.raises(ValueError):
            check_strategy(bad)
    with pytest.raises(ValueError):
        check_strategy([0.01] * 20)  # zero volatility


def test_short_sample_never_real():
    r = np.random.default_rng(5).normal(0.01, 0.01, 30)  # huge Sharpe, 30 obs
    assert check_strategy(r)["verdict"] != "edge looks real"


def test_cli_on_csv(tmp_path):
    f = tmp_path / "r.csv"
    f.write_text("date,ret\n" + "\n".join(f"d{i},{x}" for i, x in enumerate(_drift())))
    out = subprocess.run([sys.executable, "-m", "qtmath.check", str(f), "--trials", "1"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "EDGE LOOKS REAL" in out.stdout and "Max drawdown" in out.stdout

    prices = tmp_path / "p.csv"
    prices.write_text("\n".join(str(x) for x in 100 * np.cumprod(1 + _drift())))
    out = subprocess.run([sys.executable, "-m", "qtmath.check", str(prices), "--prices"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "Verdict" in out.stdout

    out = subprocess.run([sys.executable, "-m", "qtmath.check", str(tmp_path / "missing.csv")],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 2


def test_mcp_tool_returns_verdict():
    tools = mcp_server.build_tools()
    assert "check_strategy" in tools and "main" not in tools
    res = mcp_server.call_tool(tools, "check_strategy",
                               {"returns": _drift().tolist(), "periods_per_year": 252})
    assert res["isError"] is False
    assert res["structuredContent"]["verdict"] == "edge looks real"
    json.loads(res["content"][0]["text"])
