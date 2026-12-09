import numpy as np
import pytest

from qtmath.level01_probability import (
    bayes_rule, bayes_posterior, expected_sum, expected_portfolio_pnl,
    expected_fixed_points, variance, variance_of_sum, total_expectation,
    expected_trials_until_success, geometric_pmf, poisson_pmf, poisson_cdf,
    normal_coverage, coupon_collector_expectation,
)


# 1.1 Bayes
def test_bayes_sheet_example():
    assert bayes_posterior(0.01, 0.99, 0.01) == pytest.approx(0.5)

def test_bayes_rule_direct():
    assert bayes_rule(0.99, 0.01, 0.99 * 0.01 + 0.01 * 0.99) == pytest.approx(0.5)

def test_bayes_regime_update():
    # prior 10% regime change, signal fires 80% / 20% of the time
    assert bayes_posterior(0.1, 0.8, 0.2) == pytest.approx(0.08 / 0.26)

def test_bayes_edges():
    assert bayes_posterior(0.0, 0.9, 0.1) == 0.0
    with pytest.raises(ValueError):
        bayes_posterior(1.2, 0.9, 0.1)
    with pytest.raises(ValueError):
        bayes_posterior(0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        bayes_rule(0.5, 0.5, 0.0)


# 1.2 Linearity
def test_fixed_points_is_one():
    for n in (1, 5, 52, 1000):
        assert expected_fixed_points(n) == pytest.approx(1.0)

def test_fixed_points_simulation():
    rng = np.random.default_rng(0)
    n = 10
    s = np.mean([(rng.permutation(n) == np.arange(n)).sum() for _ in range(20000)])
    assert s == pytest.approx(1.0, abs=0.05)

def test_expected_sum_and_book():
    assert expected_sum([1, 2, 3]) == 6.0
    assert expected_portfolio_pnl([1, 2], [100, 50]) == 200.0

def test_linearity_edges():
    with pytest.raises(ValueError):
        expected_fixed_points(0)
    with pytest.raises(ValueError):
        expected_portfolio_pnl([1, 2], [1])
    with pytest.raises(ValueError):
        expected_sum([])


# 1.3 Variance
def test_die_variance():
    assert variance([1, 2, 3, 4, 5, 6]) == pytest.approx(35 / 12)
    assert round(variance([1, 2, 3, 4, 5, 6]), 2) == 2.92

def test_variance_weights_and_constant():
    assert variance([5, 5, 5]) == 0.0
    assert variance([0, 1], [0.5, 0.5]) == pytest.approx(0.25)

def test_variance_of_sum_diversification():
    # two assets, 20% vol, rho 0.5, equal sum: var = .04+.04+2*.5*.04
    assert variance_of_sum(0.04, 0.04, 0.02) == pytest.approx(0.12)
    assert variance_of_sum(0.04, 0.04, -0.04) == pytest.approx(0.0)

def test_variance_edges():
    with pytest.raises(ValueError):
        variance([1, 2], [0.5, 0.6])
    with pytest.raises(ValueError):
        variance([1, 2], [0.5])
    with pytest.raises(ValueError):
        variance_of_sum(-1, 1, 0)
    with pytest.raises(ValueError):
        variance_of_sum(1, 1, 2)


# 1.4 Total expectation
def test_rolls_until_six():
    assert expected_trials_until_success(1 / 6) == pytest.approx(6.0)

def test_rolls_until_six_via_total_expectation():
    # E = 1/6 * 1 + 5/6 * (1 + E)  ->  E = 6 ; check the fixed point
    E = expected_trials_until_success(1 / 6)
    assert total_expectation([1 / 6, 5 / 6], [1, 1 + E]) == pytest.approx(E)

def test_total_expectation_regimes():
    assert total_expectation([0.7, 0.3], [10, -20]) == pytest.approx(1.0)

def test_total_expectation_edges():
    with pytest.raises(ValueError):
        total_expectation([0.5, 0.4], [1, 2])
    with pytest.raises(ValueError):
        total_expectation([1.0], [1, 2])
    with pytest.raises(ValueError):
        expected_trials_until_success(0)


# 1.5 Distributions
def test_coupon_collector_sheet():
    assert coupon_collector_expectation(6) == pytest.approx(14.7)
    assert round(coupon_collector_expectation(6), 1) == 14.7

def test_coupon_collector_edges():
    assert coupon_collector_expectation(1) == 1.0
    with pytest.raises(ValueError):
        coupon_collector_expectation(0)

def test_geometric():
    assert geometric_pmf(1, 0.5) == 0.5
    ks = np.arange(1, 400)
    mean = sum(k * geometric_pmf(int(k), 1 / 6) for k in ks)
    assert mean == pytest.approx(6.0, rel=1e-6)
    with pytest.raises(ValueError):
        geometric_pmf(0, 0.5)

def test_poisson():
    assert poisson_pmf(0, 2.0) == pytest.approx(np.exp(-2))
    assert poisson_pmf(2, 3.0) == pytest.approx(9 * np.exp(-3) / 2)
    assert poisson_pmf(np.arange(200), 4.0).sum() == pytest.approx(1.0)
    assert poisson_cdf(2, 3.0) == pytest.approx(np.exp(-3) * (1 + 3 + 4.5))
    with pytest.raises(ValueError):
        poisson_pmf(-1, 2.0)
    with pytest.raises(ValueError):
        poisson_pmf(1, -2.0)

def test_normal_68_95_997():
    assert round(normal_coverage(1), 2) == 0.68
    assert round(normal_coverage(2), 2) == 0.95
    assert round(normal_coverage(3), 3) == 0.997
    assert normal_coverage(0) == 0.0
    with pytest.raises(ValueError):
        normal_coverage(-1)
