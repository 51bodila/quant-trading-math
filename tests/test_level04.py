import math

import numpy as np
import pytest

from qtmath.level04_calculus_optimization import (
    equality_constrained_quadratic,
    gd_converges,
    gradient_descent,
    jensen_gap,
    lagrange_max_product,
    max_stable_learning_rate,
    mean_variance_weights,
    mean_variance_weights_budget,
    option_pnl_taylor,
    round_trip_return,
    sqrt_taylor,
    taylor_approx,
    volatility_drag_growth,
)


# 4.1 Taylor
def test_sqrt_101_about_10_05():
    assert sqrt_taylor(101, 10) == pytest.approx(10.05, abs=0.001)
    assert sqrt_taylor(101, 10) == pytest.approx(math.sqrt(101), abs=1e-5)


def test_option_pnl_taylor():
    assert option_pnl_taylor(0.5, 0.1, -0.02, 2.0, 1.0) == pytest.approx(1.18)
    assert option_pnl_taylor(0.5, 0.1, -0.02, 0.0, 0.0) == 0.0


def test_taylor_exact_for_quadratic_and_vector():
    out = taylor_approx(1.0, 2.0, 2.0, np.array([0.0, 1.0]))
    assert out == pytest.approx([1.0, 4.0])


# 4.2 Gradient descent
def test_gd_converges_small_lr():
    th = gradient_descent(lambda t: 2 * t, [1.0], 0.1, 200)
    assert abs(th[0]) < 1e-6


def test_gd_diverges_when_lr_too_big():
    th = gradient_descent(lambda t: 2 * t, [1.0], 1.5, 50)  # L = theta^2, curvature 2
    assert abs(th[0]) > 1e6
    assert not gd_converges(1.5, 2.0)
    assert gd_converges(0.5, 2.0)
    assert max_stable_learning_rate(2.0) == 1.0


def test_gd_bad_inputs():
    with pytest.raises(ValueError):
        gradient_descent(lambda t: t, [1.0], -0.1)
    with pytest.raises(ValueError):
        max_stable_learning_rate(0)


# 4.3 Lagrange
def test_max_xy_sum_10_is_25():
    assert lagrange_max_product(10) == (5.0, 5.0, 25.0)


def test_kkt_solver_matches_xy():
    # minimize -xy is not convex; use min x^2+y^2 s.t. x+y=10 -> 5,5
    x, lam = equality_constrained_quadratic(2 * np.eye(2), [0, 0], [[1, 1]], [10])
    assert x == pytest.approx([5.0, 5.0])
    assert lam == pytest.approx([-10.0])


def test_lagrange_bad_input():
    with pytest.raises(ValueError):
        lagrange_max_product(-1)
    with pytest.raises(ValueError):
        equality_constrained_quadratic(np.eye(2), [0, 0], [[1, 1]], [1, 2])


# 4.4 Mean-variance
def test_mv_weights_grow_with_return_shrink_with_risk():
    mu = [0.10, 0.10]
    cov = np.diag([0.04, 0.16])
    w = mean_variance_weights(mu, cov, 2.0)
    assert w == pytest.approx([1.25, 0.3125])
    assert w[0] > w[1]


def test_mv_amplifies_estimation_error():
    # two near-identical assets: tiny change in mu swings the weights hugely
    cov = np.array([[0.04, 0.0396], [0.0396, 0.04]])
    w1 = mean_variance_weights([0.10, 0.10], cov)
    w2 = mean_variance_weights([0.10, 0.101], cov)
    assert np.max(np.abs(w2 - w1)) > 10 * 0.01  # 1% input change moves weights by far more


def test_mv_budget_sums_to_one():
    w = mean_variance_weights_budget([0.08, 0.05, 0.03], np.diag([0.04, 0.02, 0.01]), 3.0)
    assert w.sum() == pytest.approx(1.0)


def test_mv_bad_inputs():
    with pytest.raises(ValueError):
        mean_variance_weights([0.1], [[0.04]], 0)
    with pytest.raises(ValueError):
        mean_variance_weights([0.1, 0.1], [[1, 2], [2, 1]])


# 4.5 Jensen
def test_volatility_drag_10_20_is_8():
    assert volatility_drag_growth(0.10, 0.20) == pytest.approx(0.08)
    assert volatility_drag_growth(0.10, 0.0) == pytest.approx(0.10)


def test_plus50_minus50_down_25():
    assert round_trip_return(0.5, -0.5) == pytest.approx(-0.25)


def test_jensen_gap_convex_nonnegative():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 1000)
    assert jensen_gap(np.exp, x) > 0
    assert jensen_gap(lambda v: v**2, [1.0, 3.0]) == pytest.approx(1.0)
    assert jensen_gap(lambda v: 2 * v, x) == pytest.approx(0.0, abs=1e-12)


def test_jensen_bad_inputs():
    with pytest.raises(ValueError):
        jensen_gap(np.exp, [])
    with pytest.raises(ValueError):
        round_trip_return(-1.0)
    with pytest.raises(ValueError):
        volatility_drag_growth(0.1, -0.2)
