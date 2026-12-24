"""check_strategy must give honest verdicts, reuse the level modules and work via CLI and MCP."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from qtmath import check, mcp_server
from qtmath.check import check_strategy
from qtmath.level02_statistics import sharpe_t_stat_autocorr
from qtmath.level08_portfolio_risk import sharpe_ratio
from qtmath.level10_research_ml import deflated_sharpe_ratio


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


@pytest.mark.parametrize("copies", [np.repeat, np.tile], ids=["rows", "history"])
@pytest.mark.parametrize("trials", [1, 50])
def test_repeating_example_does_not_add_evidence(copies, trials):
    path = Path(__file__).resolve().parents[1] / "examples" / "synthetic_returns.csv"
    r = np.loadtxt(path, skiprows=1)
    original = check_strategy(r, n_trials=trials)
    repeated = copies(r, 2)
    res = check_strategy(repeated, n_trials=trials)
    assert res["verdict"] == original["verdict"] != "edge looks real"
    for key in ("n_effective", "sharpe_t", "sharpe_p", "psr", "dsr", "min_track_record"):
        assert res[key] == original[key]
    assert any("repeat" in reason.lower() for reason in res["reasons"])
    assert res["n_obs"] == len(repeated)
    assert res["max_drawdown"] == pytest.approx(check._drawdown_stats(repeated)[0])


def test_overlap_reduces_evidence_without_exact_duplicates():
    # Each overlapping five-period mean shares four innovations with its neighbour.
    noise = np.random.default_rng(77).normal(size=304)
    r = np.convolve(noise, np.ones(5) / 5, mode="valid")
    r = (r - r.mean()) / r.std(ddof=1) * 0.01 + 0.0015
    res = check_strategy(r)
    assert res["verdict"] != "edge looks real"
    assert 0 < res["n_effective"] < len(r) / 2
    assert res["sharpe_t"] == pytest.approx(sharpe_t_stat_autocorr(r), rel=0.01)
    assert res["sharpe_p"] == pytest.approx(2 * stats.norm.sf(abs(res["sharpe_t"])))
    assert res["psr"] < check.REAL_PROB
    assert res["n_effective"] < res["min_track_record"] < len(r)
    assert any("effective" in reason for reason in res["reasons"])
    assert check_strategy(r[::-1])["n_effective"] == res["n_effective"]
    # An explicit cross-trial spread is already annualized and must not be inflated.
    many = check_strategy(r, n_trials=5, trials_sharpe_std=0.4, risk_free=0.03)
    expected = deflated_sharpe_ratio(sharpe_ratio(r, 0.03 / 252), 5, 0.4 / np.sqrt(252),
                                     res["n_effective"], res["skew"], res["kurtosis"])
    assert many["dsr"] == pytest.approx(expected)


def test_ordinary_ties_do_not_remove_observations_or_increase_evidence():
    r = [0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.0, 0.0]
    res = check_strategy(r)
    assert res["n_effective"] == len(r)
    assert res["sharpe_t"] == pytest.approx(0)
    assert res["psr"] == pytest.approx(0.5)


def test_repetition_cannot_clear_minimum_sample_size():
    res = check_strategy(np.repeat(_drift(30) + 0.01, 4))
    assert res["n_effective"] <= 30 < check.MIN_OBS <= res["n_obs"]
    assert res["verdict"] != "edge looks real"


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


@pytest.mark.parametrize("returns, expected", [
    ([-0.10] + [0.0] * 99, 0.02),                # zero VaR, one loss in the worst five
    ([-0.10] + [-0.01] * 9 + [0.0] * 90, 0.028),  # four of nine tied returns
    ([-0.10, -0.04] + [0.0] * 28, 0.08),         # worst 1.5 observations
    ([-0.10] + [0.0] * 9, 0.10),                 # less than one observation
    ([0.01, 0.02] * 10, 0.0),                    # no losses
])
def test_historical_es_uses_exact_tail_mass(returns, expected):
    res = check_strategy(returns, confidence=0.95)
    assert res["es_historical"] == pytest.approx(expected)
    assert res["var_historical"] == pytest.approx(max(0.0, -np.quantile(returns, 0.05)))


def test_repeated_crash_series_in_cli_and_mcp(tmp_path):
    r = np.repeat([0.0] * 99 + [-0.10], 2)
    path = tmp_path / "repeated.csv"
    np.savetxt(path, r)
    cli = subprocess.run([sys.executable, "-m", "qtmath.check", str(path), "--json"],
                         capture_output=True, text=True, check=True, timeout=60)
    result = json.loads(cli.stdout)
    mcp = mcp_server.call_tool(mcp_server.build_tools(), "check_strategy", {"returns": r.tolist()})
    assert result == mcp["structuredContent"]
    assert result["n_obs"] == 200 and result["n_effective"] == 100
    assert result["es_historical"] == pytest.approx(0.02)
    assert result["max_drawdown"] == pytest.approx(0.19)
    assert not any("understates" in reason for reason in result["reasons"])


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
