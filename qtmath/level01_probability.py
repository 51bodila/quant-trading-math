"""Level 1: probability. The language of uncertainty.

Five formulas: Bayes' rule, linearity of expectation, variance,
total expectation and the key distributions.
Depends only on numpy and scipy.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats

__all__ = [
    "bayes_rule",
    "bayes_posterior",
    "expected_sum",
    "expected_portfolio_pnl",
    "expected_fixed_points",
    "variance",
    "variance_of_sum",
    "total_expectation",
    "expected_trials_until_success",
    "geometric_pmf",
    "poisson_pmf",
    "poisson_cdf",
    "normal_coverage",
    "coupon_collector_expectation",
]


def _prob(x: float, name: str) -> float:
    x = float(x)
    if not (0.0 <= x <= 1.0) or np.isnan(x):
        raise ValueError(f"{name} must be in [0, 1], got {x}")
    return x


def _as_array(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        a = a.reshape(1)
    if a.size == 0:
        raise ValueError(f"{name} must not be empty")
    return a


# ---------------------------------------------------------------- 1.1 Bayes

def bayes_rule(p_b_given_a: float, p_a: float, p_b: float) -> float:
    """P(A | B) = P(B | A) P(A) / P(B).

    Args:
        p_b_given_a: likelihood P(B | A), in [0, 1].
        p_a: prior P(A), in [0, 1].
        p_b: evidence P(B), in (0, 1].
    Returns:
        Posterior P(A | B).

    >>> round(bayes_rule(0.99, 0.01, 0.0198), 4)
    0.5
    """
    p_b_given_a = _prob(p_b_given_a, "p_b_given_a")
    p_a = _prob(p_a, "p_a")
    p_b = _prob(p_b, "p_b")
    if p_b == 0.0:
        raise ValueError("p_b must be greater than 0")
    post = p_b_given_a * p_a / p_b
    if post > 1.0 + 1e-12:
        raise ValueError("inconsistent inputs: posterior above 1")
    return min(post, 1.0)


def bayes_posterior(prior: float, p_pos_given_a: float, p_pos_given_not_a: float) -> float:
    """Posterior P(A | positive) with the evidence expanded by total probability.

    Args:
        prior: P(A), e.g. share of sick people or probability of a regime change.
        p_pos_given_a: P(positive | A), the hit rate.
        p_pos_given_not_a: P(positive | not A), the false alarm rate.
    Returns:
        P(A | positive).

    >>> round(bayes_posterior(0.01, 0.99, 0.01), 4)
    0.5
    """
    prior = _prob(prior, "prior")
    tp = _prob(p_pos_given_a, "p_pos_given_a")
    fp = _prob(p_pos_given_not_a, "p_pos_given_not_a")
    evidence = tp * prior + fp * (1.0 - prior)
    if evidence == 0.0:
        raise ValueError("evidence has probability 0, posterior undefined")
    return tp * prior / evidence


# ------------------------------------------------- 1.2 Linearity of expectation

def expected_sum(means: Sequence[float]) -> float:
    """E[X1 + ... + Xn] = sum of E[Xi], dependence does not matter.

    >>> expected_sum([1.0, 2.5, -0.5])
    3.0
    """
    return float(np.sum(_as_array(means, "means")))


def expected_portfolio_pnl(weights: Sequence[float], expected_pnls: Sequence[float]) -> float:
    """Expected P&L of a book = sum of weight * expected P&L per position.

    >>> expected_portfolio_pnl([1, 2], [100.0, 50.0])
    200.0
    """
    w = _as_array(weights, "weights")
    m = _as_array(expected_pnls, "expected_pnls")
    if w.shape != m.shape:
        raise ValueError("weights and expected_pnls must have the same length")
    return float(np.dot(w, m))


def expected_fixed_points(n: int) -> float:
    """Expected number of cards in their own spot after a random shuffle of n cards.

    Each card sits in its own spot with probability 1/n, so the sum is n * 1/n = 1.

    >>> expected_fixed_points(52)
    1.0
    """
    if int(n) != n or n < 1:
        raise ValueError("n must be a positive integer")
    return float(n * (1.0 / n))


# ------------------------------------------------------------- 1.3 Variance

def variance(values: Sequence[float], probs: Sequence[float] | None = None) -> float:
    """Var(X) = E[X^2] - (E[X])^2 for a discrete distribution.

    Args:
        values: outcomes.
        probs: probabilities summing to 1 (default: equal weights).
    Returns:
        Population variance.

    >>> round(variance([1, 2, 3, 4, 5, 6]), 4)
    2.9167
    """
    x = _as_array(values, "values")
    if probs is None:
        p = np.full(x.shape, 1.0 / x.size)
    else:
        p = _as_array(probs, "probs")
        if p.shape != x.shape:
            raise ValueError("values and probs must have the same length")
        if np.any(p < 0) or np.any(p > 1):
            raise ValueError("probs must be in [0, 1]")
        if not np.isclose(p.sum(), 1.0):
            raise ValueError("probs must sum to 1")
    ex = float(np.dot(p, x))
    ex2 = float(np.dot(p, x * x))
    return max(ex2 - ex * ex, 0.0)


def variance_of_sum(var_x: float, var_y: float, cov_xy: float) -> float:
    """Var(X + Y) = Var X + Var Y + 2 Cov(X, Y).

    Raises ValueError if a variance is negative or |cov| exceeds sqrt(Var X Var Y).

    >>> round(variance_of_sum(0.04, 0.04, 0.02), 4)
    0.12
    """
    if var_x < 0 or var_y < 0:
        raise ValueError("variances must be non-negative")
    if abs(cov_xy) > np.sqrt(var_x * var_y) + 1e-12:
        raise ValueError("|cov| cannot exceed sqrt(var_x * var_y)")
    return float(var_x + var_y + 2.0 * cov_xy)


# ------------------------------------------------------ 1.4 Total expectation

def total_expectation(scenario_probs: Sequence[float], conditional_means: Sequence[float]) -> float:
    """E[X] = sum over scenarios of P(Y = y) * E[X | Y = y].

    >>> total_expectation([0.7, 0.3], [10.0, -20.0])
    1.0
    """
    p = _as_array(scenario_probs, "scenario_probs")
    m = _as_array(conditional_means, "conditional_means")
    if p.shape != m.shape:
        raise ValueError("scenario_probs and conditional_means must have the same length")
    if np.any(p < 0) or np.any(p > 1) or not np.isclose(p.sum(), 1.0):
        raise ValueError("scenario_probs must be in [0, 1] and sum to 1")
    return float(np.dot(p, m))


def expected_trials_until_success(p: float) -> float:
    """Expected number of independent trials until the first success: 1 / p.

    Derived with total expectation: E = 1 + (1 - p) E.

    >>> expected_trials_until_success(1 / 6)
    6.0
    """
    p = _prob(p, "p")
    if p == 0.0:
        raise ValueError("p must be greater than 0")
    return float(round(1.0 / p, 12))


# ---------------------------------------------------- 1.5 Key distributions

def geometric_pmf(k: int, p: float) -> float:
    """P(first success on trial k) = (1 - p)^(k-1) p, k = 1, 2, ...

    >>> round(geometric_pmf(1, 1 / 6), 4)
    0.1667
    """
    p = _prob(p, "p")
    if p == 0.0:
        raise ValueError("p must be greater than 0")
    if int(k) != k or k < 1:
        raise ValueError("k must be an integer >= 1")
    return float((1.0 - p) ** (k - 1) * p)


def poisson_pmf(k, lam: float):
    """Poisson P(K = k) = lam^k e^(-lam) / k!  (k scalar or array of ints >= 0).

    >>> round(poisson_pmf(2, 3.0), 4)
    0.224
    """
    if lam < 0:
        raise ValueError("lam must be non-negative")
    ka = np.asarray(k)
    if np.any(ka < 0) or np.any(ka != np.floor(ka)):
        raise ValueError("k must be integers >= 0")
    out = stats.poisson.pmf(ka, lam)
    return float(out) if np.ndim(out) == 0 else out


def poisson_cdf(k: int, lam: float) -> float:
    """P(K <= k) for a Poisson(lam), e.g. chance of at most k orders in an interval.

    >>> round(poisson_cdf(2, 3.0), 4)
    0.4232
    """
    if lam < 0:
        raise ValueError("lam must be non-negative")
    if int(k) != k or k < 0:
        raise ValueError("k must be an integer >= 0")
    return float(stats.poisson.cdf(k, lam))


def normal_coverage(k: float) -> float:
    """Probability a normal variable lands within k standard deviations of its mean.

    >>> round(normal_coverage(1), 3), round(normal_coverage(2), 3), round(normal_coverage(3), 3)
    (0.683, 0.954, 0.997)
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    return float(stats.norm.cdf(k) - stats.norm.cdf(-k))


def coupon_collector_expectation(n: int) -> float:
    """Expected rolls to see all n faces (coupon collector): n * (1 + 1/2 + ... + 1/n).

    >>> round(coupon_collector_expectation(6), 1)
    14.7
    """
    if int(n) != n or n < 1:
        raise ValueError("n must be a positive integer")
    return float(n * np.sum(1.0 / np.arange(1, int(n) + 1)))
