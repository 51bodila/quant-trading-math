import math

import numpy as np
import pytest

from qtmath.level06_stochastic_calculus import (
    brownian_increments, doubling_strategy_ruin_probability, gamblers_ruin_unfair,
    gamblers_ruin_win_probability, gbm_expected_price, gbm_log_drift,
    gbm_terminal_price, ito_diffusion, ito_drift, ito_log_drift,
    quadratic_variation, random_walk_typical_distance, random_walk_variance,
    simulate_brownian_motion, simulate_gamblers_ruin, simulate_gbm,
    simulate_random_walk, volatility_drag,
)


# 6.1 Random walk
def test_random_walk_100_steps_distance_10():
    assert random_walk_typical_distance(100) == pytest.approx(10.0)
    assert random_walk_variance(100) == pytest.approx(100.0)


def test_random_walk_sqrt_time_scaling():
    assert random_walk_typical_distance(400) == pytest.approx(2 * random_walk_typical_distance(100))


def test_random_walk_simulation_matches_theory():
    w = simulate_random_walk(100, 20000, seed=1)
    assert w.shape == (20000, 101)
    assert np.std(w[:, -1]) == pytest.approx(10.0, rel=0.03)


def test_random_walk_invalid():
    with pytest.raises(ValueError):
        random_walk_variance(-1)
    with pytest.raises(ValueError):
        random_walk_variance(10, sigma=-0.1)
    with pytest.raises(ValueError):
        simulate_random_walk(10, 0)


# 6.2 Brownian motion
def test_brownian_terminal_variance_is_t():
    w = simulate_brownian_motion(100, 2.0, 20000, seed=2)
    assert w[:, 0].tolist() == [0.0] * 20000
    assert np.var(w[:, -1]) == pytest.approx(2.0, rel=0.05)
    assert np.mean(w[:, -1]) == pytest.approx(0.0, abs=0.05)


def test_dW_squared_equals_dt():
    # (dW)^2 = dt: the sum of squared increments converges to t, not 0
    w = simulate_brownian_motion(100000, 1.0, 1, seed=3)[0]
    assert quadratic_variation(w) == pytest.approx(1.0, abs=0.02)
    # a smooth path has quadratic variation tending to 0
    smooth = np.linspace(0, 1, 100001)
    assert quadratic_variation(smooth) < 1e-4


def test_brownian_invalid():
    with pytest.raises(ValueError):
        brownian_increments(0)
    with pytest.raises(ValueError):
        brownian_increments(10, t=0)
    with pytest.raises(ValueError):
        quadratic_variation([1.0])


# 6.3 GBM
def test_gbm_formula_value():
    assert gbm_terminal_price(100, 0.1, 0.2, 1.0, 0.0) == pytest.approx(100 * math.exp(0.08))


def test_gbm_never_negative():
    # even for extreme negative shocks the exponential stays positive
    prices = gbm_terminal_price(100, 0.05, 0.5, 1.0, np.array([-10.0, -5.0, 0.0, 5.0]))
    assert np.all(prices > 0)
    assert np.all(simulate_gbm(100, 0.05, 0.9, 1.0, 100, 200, seed=4) > 0)


def test_gbm_mean_matches_exp_mu_t():
    paths = simulate_gbm(100, 0.1, 0.2, 1.0, 50, 200000, seed=5)
    assert paths[:, -1].mean() == pytest.approx(gbm_expected_price(100, 0.1, 1.0), rel=0.01)


def test_gbm_invalid():
    with pytest.raises(ValueError):
        gbm_terminal_price(-1, 0.1, 0.2, 1.0, 0.0)
    with pytest.raises(ValueError):
        gbm_terminal_price(100, 0.1, -0.2, 1.0, 0.0)
    with pytest.raises(ValueError):
        gbm_expected_price(0, 0.1, 1.0)


# 6.4 Ito
def test_ito_log_drift_is_mu_minus_half_sigma_sq():
    assert ito_log_drift(0.10, 0.20) == pytest.approx(0.08)
    assert gbm_log_drift(0.10, 0.20) == pytest.approx(0.08)
    assert volatility_drag(0.20) == pytest.approx(0.02)


def test_ito_reduces_to_chain_rule_when_no_noise():
    assert ito_drift(1.0, 2.0, 5.0, 3.0, 0.0) == pytest.approx(1.0 + 3.0 * 2.0)
    assert ito_diffusion(2.0, 0.5) == pytest.approx(1.0)


def test_ito_square_function():
    # f = x^2: drift 2 x mu + sigma^2
    assert ito_drift(0.0, 2 * 3.0, 2.0, 0.1, 0.2) == pytest.approx(2 * 3 * 0.1 + 0.04)


def test_ito_invalid():
    with pytest.raises(ValueError):
        ito_drift(0, 1, 0, 0.1, -0.2)
    with pytest.raises(ValueError):
        volatility_drag(-1)


# 6.5 Martingales / ruin
def test_gamblers_ruin_30_of_100():
    assert gamblers_ruin_win_probability(30, 100) == pytest.approx(0.30)
    assert gamblers_ruin_unfair(30, 100, 0.5) == pytest.approx(0.30)


def test_gamblers_ruin_monte_carlo():
    assert simulate_gamblers_ruin(30, 100, 0.5, 20000, seed=6) == pytest.approx(0.30, abs=0.02)


def test_unfair_game_is_worse():
    assert gamblers_ruin_unfair(30, 100, 0.48) < 0.30
    assert gamblers_ruin_unfair(30, 100, 0.52) > 0.30
    assert gamblers_ruin_unfair(0, 100, 0.5) == 0.0
    assert gamblers_ruin_unfair(100, 100, 0.5) == 1.0


def test_unfair_game_large_target_does_not_overflow():
    assert gamblers_ruin_unfair(10, 2000, 0.4) == 0.0  # exact ~1e-350 rounds to 0.0
    assert gamblers_ruin_unfair(1800, 2000, 0.4) == pytest.approx(
        6.049899898193749e-36, rel=1e-12)
    assert gamblers_ruin_unfair(1990, 2000, 0.4) == pytest.approx(
        1 - gamblers_ruin_unfair(10, 2000, 0.6), rel=1e-9)
    r = 0.52 / 0.48
    old = (1 - r**30) / (1 - r**100)
    assert gamblers_ruin_unfair(30, 100, 0.48) == pytest.approx(old, rel=1e-12)


def test_doubling_does_not_beat_fair_game():
    # bankroll 1023 survives 10 losses; ruin chance 1/1024; win +1 otherwise.
    ruin = doubling_strategy_ruin_probability(1023, 1.0, 0.5)
    assert ruin == pytest.approx(1 / 1024)
    expected = (1 - ruin) * 1.0 - ruin * 1023.0
    assert expected == pytest.approx(0.0, abs=1e-9)


def test_ruin_invalid():
    with pytest.raises(ValueError):
        gamblers_ruin_win_probability(120, 100)
    with pytest.raises(ValueError):
        gamblers_ruin_unfair(10, 100, 1.5)
    with pytest.raises(ValueError):
        doubling_strategy_ruin_probability(0)
