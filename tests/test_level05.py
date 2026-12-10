import math

import numpy as np
import pytest

from qtmath.level05_time_series import (
    log_returns, simple_returns, annualize_vol, deannualize_vol,
    autocorrelation, acf, adf_statistic, adf_test, coint_test, mackinnon_coint_crit, hedge_ratio, spread,
    mean_reversion_speed, half_life, half_life_from_series,
    garch_variance_path, garch_next_variance, garch_long_run_variance,
    garch_forecast, garch_neg_loglik,
)


# 5.1 sheet: 1% daily vol is about 15.9% a year
def test_annualize_sheet():
    assert annualize_vol(0.01) == pytest.approx(0.159, abs=5e-4)


def test_deannualize_roundtrip():
    assert deannualize_vol(annualize_vol(0.02)) == pytest.approx(0.02)


def test_annualize_invalid():
    with pytest.raises(ValueError):
        annualize_vol(-0.01)
    with pytest.raises(ValueError):
        annualize_vol(0.01, periods=0)


def test_log_returns_add_up():
    p = np.array([100.0, 110.0, 99.0, 105.0])
    assert log_returns(p).sum() == pytest.approx(math.log(105 / 100))
    # simple returns do not add up
    assert simple_returns(p).sum() != pytest.approx(105 / 100 - 1)


def test_log_returns_symmetry():
    # +10% then back: log returns cancel, simple returns do not
    p = [100.0, 110.0, 100.0]
    assert log_returns(p).sum() == pytest.approx(0.0)
    assert (1 + simple_returns(p)).prod() == pytest.approx(1.0)


def test_log_returns_invalid():
    with pytest.raises(ValueError):
        log_returns([100, -1])
    with pytest.raises(ValueError):
        log_returns([100])


# 5.2 sheet: positive = momentum, negative = mean reversion
def test_autocorr_negative_alternating():
    assert autocorrelation([1, -1, 1, -1, 1, -1], 1) < -0.8


def test_autocorr_positive_trend():
    assert autocorrelation(np.arange(50.0), 1) > 0.9


def test_autocorr_ar1_recovers_phi():
    rng = np.random.default_rng(0)
    x = np.zeros(20000)
    e = rng.normal(size=x.size)
    for t in range(1, x.size):
        x[t] = 0.5 * x[t - 1] + e[t]
    assert autocorrelation(x, 1) == pytest.approx(0.5, abs=0.03)
    assert autocorrelation(x, 2) == pytest.approx(0.25, abs=0.03)


def test_autocorr_edges():
    assert autocorrelation([1, 2, 3], 0) == 1.0
    with pytest.raises(ValueError):
        autocorrelation([1, 2, 3], 3)
    with pytest.raises(ValueError):
        autocorrelation([2, 2, 2], 1)
    assert acf(np.arange(10.0), 3).shape == (4,)


# 5.3 sheet: prices not stationary, returns roughly are
def test_adf_prices_vs_returns():
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.01, 1000)
    prices = 100 * np.exp(np.cumsum(returns))
    assert not adf_test(prices)["stationary_5pct"]
    assert adf_test(returns)["stationary_5pct"]


def test_adf_mean_reverting_series():
    rng = np.random.default_rng(3)
    x = np.zeros(1000)
    for t in range(1, 1000):
        x[t] = 0.8 * x[t - 1] + rng.normal()
    assert adf_statistic(x, lags=1) < -2.86


def test_adf_invalid():
    with pytest.raises(ValueError):
        adf_statistic([1, 2, 3])
    with pytest.raises(ValueError):
        adf_statistic(np.arange(20.0), lags=-1)


# 5.4 sheet: lambda = -0.05 gives a 13.5-day half-life (discrete, -ln2/ln(1+lambda))
def test_half_life_sheet():
    assert half_life(-0.05) == pytest.approx(13.51, abs=0.01)


def test_half_life_halving_each_bar_is_one():
    assert half_life(-0.5) == pytest.approx(1.0)
    s = 0.5 ** np.arange(40)
    assert half_life_from_series(s) == pytest.approx(1.0, abs=0.02)


def test_half_life_oscillating_and_bounds():
    # lambda = -1.5: s flips sign, amplitude shrinks by 0.5 per bar
    assert half_life(-1.5) == pytest.approx(1.0)
    assert half_life(-1.0) == 0.0
    with pytest.raises(ValueError):
        half_life(-2.0)
    with pytest.raises(ValueError):
        half_life(-2.5)


def test_half_life_invalid():
    with pytest.raises(ValueError):
        half_life(0.05)
    with pytest.raises(ValueError):
        half_life(0.0)


def test_half_life_recovered_from_ou():
    rng = np.random.default_rng(7)
    lam = -0.05
    s = np.zeros(20000)
    for t in range(1, s.size):
        s[t] = s[t - 1] + lam * s[t - 1] + rng.normal(0, 0.1)
    assert mean_reversion_speed(s) == pytest.approx(lam, abs=0.01)
    assert half_life_from_series(s) == pytest.approx(13.5, rel=0.25)


def test_random_walk_not_reverting_flag():
    s = np.cumsum(np.ones(100))
    assert half_life_from_series(s) == math.inf


def test_cointegrated_pair_spread():
    rng = np.random.default_rng(5)
    lb = np.cumsum(rng.normal(0, 0.01, 2000)) + 4.0
    noise = np.zeros(2000)
    for t in range(1, 2000):
        noise[t] = 0.9 * noise[t - 1] + rng.normal(0, 0.005)
    la = 1.5 * lb + noise
    beta, _ = hedge_ratio(la, lb)
    assert beta == pytest.approx(1.5, abs=0.05)
    s = spread(np.exp(la), np.exp(lb))
    assert adf_test(s)["stationary_5pct"]
    assert coint_test(la, lb)["cointegrated_5pct"]


def test_spread_invalid():
    with pytest.raises(ValueError):
        spread([1, 2, 3], [1, 2], beta=1.0)
    with pytest.raises(ValueError):
        spread([1, -2, 3], [1, 2, 3], beta=1.0)
    with pytest.raises(ValueError):
        hedge_ratio([1, 2, 3], [1, 1, 1])


# 5.5 sheet: long-run variance = omega / (1 - alpha - beta)
def test_long_run_variance():
    assert garch_long_run_variance(0.1, 0.1, 0.8) == pytest.approx(1.0)
    assert garch_long_run_variance(0.00001, 0.08, 0.9) == pytest.approx(0.0005)


def test_long_run_nonstationary():
    with pytest.raises(ValueError):
        garch_long_run_variance(0.1, 0.2, 0.8)


def test_garch_update_and_clustering():
    # a shock raises next-day variance; calm keeps it low
    calm = garch_next_variance(0.1, 0.1, 0.8, 0.0, 1.0)
    storm = garch_next_variance(0.1, 0.1, 0.8, 3.0, 1.0)
    assert storm > calm
    assert storm == pytest.approx(0.1 + 0.9 + 0.8)


def test_garch_path_and_forecast_converge():
    path = garch_variance_path([0.0, 0.0, 0.0], 0.1, 0.1, 0.8, init_var=1.0)
    assert path.tolist() == pytest.approx([1.0, 0.9, 0.82])
    f = garch_forecast(0.1, 0.1, 0.8, 5.0, 200)
    assert f[0] == 5.0
    assert f[-1] == pytest.approx(1.0, abs=1e-6)


def test_garch_invalid_and_loglik():
    with pytest.raises(ValueError):
        garch_next_variance(-1, 0.1, 0.8, 1.0, 1.0)
    with pytest.raises(ValueError):
        garch_forecast(0.1, 0.1, 0.8, 1.0, 0)
    r = np.random.default_rng(0).normal(size=200)
    assert math.isfinite(garch_neg_loglik((0.1, 0.1, 0.8), r))


def test_garch_fit_recovers_params():
    from scipy.optimize import minimize
    rng = np.random.default_rng(11)
    n, w, a, b = 5000, 0.05, 0.1, 0.85
    r = np.zeros(n)
    v = w / (1 - a - b)
    for t in range(n):
        r[t] = math.sqrt(v) * rng.normal()
        v = w + a * r[t] ** 2 + b * v
    res = minimize(lambda p: garch_neg_loglik(p, r), [0.1, 0.05, 0.8],
                   bounds=[(1e-6, 1), (0, 0.5), (0, 0.999)], method="L-BFGS-B")
    assert res.x[1] + res.x[2] == pytest.approx(a + b, abs=0.05)


def test_mackinnon_coint_crit_values():
    c = mackinnon_coint_crit(10**7)
    assert c["1%"] == pytest.approx(-3.896, abs=0.002)
    assert c["5%"] == pytest.approx(-3.336, abs=0.002)
    assert c["10%"] == pytest.approx(-3.044, abs=0.002)
    # stricter than plain ADF, and stricter in small samples
    assert mackinnon_coint_crit(100)["5%"] < -2.86
    assert mackinnon_coint_crit(50)["5%"] < mackinnon_coint_crit(500)["5%"]
    with pytest.raises(ValueError):
        mackinnon_coint_crit(5)


def test_independent_random_walks_flagged_near_5pct():
    rng = np.random.default_rng(2024)
    n_pairs, flagged, naive = 300, 0, 0
    for _ in range(n_pairs):
        a = np.cumsum(rng.normal(size=250))
        b = np.cumsum(rng.normal(size=250))
        flagged += coint_test(a, b)["cointegrated_5pct"]
        beta, c = hedge_ratio(a, b)
        naive += adf_test(a - beta * b - c)["stationary_5pct"]
    assert 0.02 <= flagged / n_pairs <= 0.09
    assert naive / n_pairs > 0.15  # ordinary ADF on a fitted spread is badly oversized
