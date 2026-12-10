import math

import numpy as np
import pytest

from qtmath.level02_statistics import (
    bonferroni_alpha, correlation, expected_false_wins, ols_beta,
    ols_beta_one_variable, ols_fit, periods_for_t_stat,
    prob_at_least_one_false_win, r_squared, required_sample_size,
    sample_standard_error, sharpe_p_value, sharpe_t_stat, sharpe_t_stat_autocorr, standard_error,
    tests_for_false_win_prob as n_tests_for_prob,
)


# 2.1
def test_halve_error_needs_4x_data():
    assert standard_error(1.0, 400) == pytest.approx(standard_error(1.0, 100) / 2)


def test_standard_error_values_and_vector():
    assert standard_error(0.02, 100) == pytest.approx(0.002)
    assert standard_error(1.0, [4, 16]) == pytest.approx([0.5, 0.25])


def test_standard_error_invalid():
    with pytest.raises(ValueError):
        standard_error(-1, 10)
    with pytest.raises(ValueError):
        standard_error(1, 0)


def test_sample_standard_error():
    assert sample_standard_error([1, 2, 3, 4, 5]) == pytest.approx(math.sqrt(2.5 / 5))
    with pytest.raises(ValueError):
        sample_standard_error([1.0])


def test_required_sample_size():
    assert required_sample_size(1.0, 0.05) == pytest.approx(400)
    with pytest.raises(ValueError):
        required_sample_size(1.0, 0)


# 2.2
def test_monthly_sharpe_sheet_number():
    assert sharpe_t_stat(0.2, 36) == pytest.approx(1.2)
    assert sharpe_t_stat(0.2, 36) < 1.96  # not significant


def test_annual_sharpe_interview_number():
    assert sharpe_t_stat(1.0, 4) == pytest.approx(2.0)


def test_sharpe_p_value_and_periods():
    assert sharpe_p_value(1.0, 4) == pytest.approx(0.0455, abs=1e-4)
    assert sharpe_p_value(1.0, 4, two_sided=False) == pytest.approx(0.02275, abs=1e-4)
    assert periods_for_t_stat(1.0, 2.0) == pytest.approx(4.0)
    assert periods_for_t_stat(0.2, 2.0) == pytest.approx(100.0)


def test_sharpe_invalid():
    with pytest.raises(ValueError):
        sharpe_t_stat(1.0, 0)
    with pytest.raises(ValueError):
        periods_for_t_stat(0.0)


# 2.3
def test_one_variable_beta_derivation_matches_matrix_form():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = 1.5 * x + rng.normal(size=200)
    b1 = ols_beta_one_variable(x, y)
    b2 = ols_beta(x - x.mean(), y - y.mean())[0]
    assert b1 == pytest.approx(b2)
    assert b1 == pytest.approx(np.cov(x, y)[0, 1] / np.var(x, ddof=1))


def test_ols_beta_multi_matches_normal_equations():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.01 * rng.normal(size=100)
    expected = np.linalg.inv(X.T @ X) @ X.T @ y
    assert ols_beta(X, y) == pytest.approx(expected)
    assert ols_beta(X, y, add_intercept=True).shape == (4,)


def test_hedge_ratio_and_fit():
    assert ols_beta_one_variable([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(2.0)
    a, b, r2 = ols_fit([1, 2, 3, 4], [3, 5, 7, 9])
    assert (a, b, r2) == pytest.approx((1.0, 2.0, 1.0))


def test_ols_invalid():
    with pytest.raises(ValueError):
        ols_beta([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        ols_beta_one_variable([1, 1, 1], [1, 2, 3])


# 2.4
def test_corr_x_x2_zero_but_dependent():
    x = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=float)
    assert correlation(x, x ** 2) == pytest.approx(0.0, abs=1e-12)
    assert not np.allclose(x ** 2, (x ** 2).mean())  # X^2 still depends on X


def test_correlation_extremes_and_invalid():
    assert correlation([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert correlation([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        correlation([1, 1, 1], [1, 2, 3])


def test_r_squared_equals_rho_squared_for_ols():
    rng = np.random.default_rng(2)
    x = rng.normal(size=300)
    y = 0.1 * x + rng.normal(size=300)
    _, _, r2 = ols_fit(x, y)
    assert r2 == pytest.approx(correlation(x, y) ** 2)
    assert r2 < 0.05  # tiny R^2 still possible


def test_r_squared_edges():
    assert r_squared([1, 2, 3], [1, 2, 3]) == 1.0
    assert r_squared([1, 2, 3], [2, 2, 2]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        r_squared([1, 1, 1], [1, 1, 1])


# 2.5
def test_20_tests_at_5_percent():
    assert prob_at_least_one_false_win(20, 0.05) == pytest.approx(0.6415, abs=1e-4)
    assert round(prob_at_least_one_false_win(20, 0.05), 2) == 0.64


def test_best_backtest_overstated_expected_wins():
    assert expected_false_wins(20, 0.05) == pytest.approx(1.0)
    assert expected_false_wins(100, 0.05) == pytest.approx(5.0)


def test_multiple_testing_edges_and_fix():
    assert prob_at_least_one_false_win(0, 0.05) == 0.0
    assert prob_at_least_one_false_win(1, 0.05) == pytest.approx(0.05)
    assert prob_at_least_one_false_win([1, 20]) == pytest.approx([0.05, 0.6415], abs=1e-4)
    assert bonferroni_alpha(0.05, 20) == pytest.approx(0.0025)
    assert prob_at_least_one_false_win(20, bonferroni_alpha(0.05, 20)) < 0.05
    assert n_tests_for_prob(0.5, 0.05) == pytest.approx(13.51, abs=0.01)
    with pytest.raises(ValueError):
        prob_at_least_one_false_win(5, 1.5)
    with pytest.raises(ValueError):
        bonferroni_alpha(0.05, 0)


def test_sharpe_t_stat_autocorr():
    rng = np.random.default_rng(0)
    # iid: close to the plain formula
    r = rng.normal(0.1, 1.0, 2000)
    plain = sharpe_t_stat(r.mean() / r.std(ddof=1), r.size)
    assert sharpe_t_stat_autocorr(r) == pytest.approx(plain, rel=0.15)
    # positively autocorrelated (AR(1), phi=0.6): smaller t
    e = rng.normal(0.0, 1.0, 2000)
    x = np.zeros(2000)
    for t in range(1, 2000):
        x[t] = 0.6 * x[t - 1] + e[t]
    x += 0.1
    plain = sharpe_t_stat(x.mean() / x.std(ddof=1), x.size)
    assert sharpe_t_stat_autocorr(x) < 0.8 * plain
    assert sharpe_t_stat_autocorr(x, max_lag=0) == pytest.approx(plain)
    with pytest.raises(ValueError):
        sharpe_t_stat_autocorr([0.01, 0.01, 0.01])
    with pytest.raises(ValueError):
        sharpe_t_stat_autocorr([0.1, 0.2])
