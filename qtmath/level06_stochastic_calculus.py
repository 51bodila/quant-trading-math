"""Level 6 · Stochastic calculus.

Tagline: the math of random paths.

Tools used in the industry: numpy (Monte Carlo).

Formulas:
    6.1 Random walk
    6.2 Brownian motion
    6.3 Geometric Brownian motion
    6.4 Ito's lemma
    6.5 Martingales and gambler's ruin
"""
from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np

__all__ = [
    "random_walk_variance",
    "random_walk_typical_distance",
    "simulate_random_walk",
    "brownian_increments",
    "simulate_brownian_motion",
    "quadratic_variation",
    "gbm_terminal_price",
    "gbm_expected_price",
    "simulate_gbm",
    "gbm_log_drift",
    "volatility_drag",
    "ito_drift",
    "ito_diffusion",
    "ito_log_drift",
    "gamblers_ruin_win_probability",
    "gamblers_ruin_unfair",
    "simulate_gamblers_ruin",
    "doubling_strategy_ruin_probability",
]

ArrayLike = Union[float, int, np.ndarray, list, tuple]


def _check_nonneg(name: str, value: float) -> None:
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- 6.1 Random walk

def random_walk_variance(t: ArrayLike, sigma: float = 1.0) -> np.ndarray:
    """Variance of a random walk after t steps: Var = t * sigma^2.

    Args:
        t: number of steps (or time), >= 0.
        sigma: standard deviation of one step, >= 0.
    Returns:
        Variance of S_t - S_0.

    >>> float(random_walk_variance(100))
    100.0
    """
    _check_nonneg("sigma", sigma)
    t_arr = np.asarray(t, dtype=float)
    if np.any(t_arr < 0):
        raise ValueError("t must be >= 0")
    return t_arr * sigma**2


def random_walk_typical_distance(t: ArrayLike, sigma: float = 1.0) -> np.ndarray:
    """Typical distance from the start (one standard deviation): sigma * sqrt(t).

    >>> float(random_walk_typical_distance(100))
    10.0
    """
    return np.sqrt(random_walk_variance(t, sigma))


def simulate_random_walk(
    n_steps: int, n_paths: int = 1, s0: float = 0.0, seed: Optional[int] = None
) -> np.ndarray:
    """Simulate fair +1/-1 random walks.

    Returns:
        Array of shape (n_paths, n_steps + 1); column 0 is s0.

    >>> simulate_random_walk(100, 5, seed=1).shape
    (5, 101)
    """
    if n_steps < 0 or n_paths < 1:
        raise ValueError("n_steps must be >= 0 and n_paths >= 1")
    steps = _rng(seed).choice([-1.0, 1.0], size=(n_paths, n_steps))
    out = np.empty((n_paths, n_steps + 1))
    out[:, 0] = s0
    out[:, 1:] = s0 + np.cumsum(steps, axis=1)
    return out


# ---------------------------------------------------------------- 6.2 Brownian motion

def brownian_increments(
    n_steps: int, t: float = 1.0, n_paths: int = 1, seed: Optional[int] = None
) -> np.ndarray:
    """Independent Brownian increments dW ~ N(0, dt) with dt = t / n_steps.

    Returns:
        Array of shape (n_paths, n_steps).

    >>> brownian_increments(250, 1.0, 3, seed=0).shape
    (3, 250)
    """
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps and n_paths must be >= 1")
    if not np.isfinite(t) or t <= 0:
        raise ValueError("t must be > 0")
    dt = t / n_steps
    return _rng(seed).normal(0.0, math.sqrt(dt), size=(n_paths, n_steps))


def simulate_brownian_motion(
    n_steps: int, t: float = 1.0, n_paths: int = 1, seed: Optional[int] = None
) -> np.ndarray:
    """Simulate Brownian paths W with W_0 = 0, W_t ~ N(0, t).

    Returns:
        Array of shape (n_paths, n_steps + 1).

    >>> simulate_brownian_motion(10, 1.0, 2, seed=0)[:, 0].tolist()
    [0.0, 0.0]
    """
    dw = brownian_increments(n_steps, t, n_paths, seed)
    out = np.zeros((n_paths, n_steps + 1))
    out[:, 1:] = np.cumsum(dw, axis=1)
    return out


def quadratic_variation(path: ArrayLike) -> float:
    """Sum of squared increments of a path. For Brownian motion this tends to t,
    which is the meaning of (dW)^2 = dt.

    >>> round(quadratic_variation([0.0, 1.0, 0.0]), 6)
    2.0
    """
    p = np.asarray(path, dtype=float)
    if p.ndim != 1 or p.size < 2:
        raise ValueError("path must be 1-D with at least 2 points")
    return float(np.sum(np.diff(p) ** 2))


# ---------------------------------------------------------------- 6.3 GBM

def gbm_terminal_price(
    s0: ArrayLike, mu: float, sigma: float, t: float, w_t: ArrayLike
) -> np.ndarray:
    """Exact GBM solution: S_t = S0 * exp((mu - sigma^2/2) t + sigma W_t).

    Always positive when s0 > 0.

    >>> round(float(gbm_terminal_price(100, 0.1, 0.2, 1.0, 0.0)), 4)
    108.3287
    """
    _check_nonneg("sigma", sigma)
    _check_nonneg("t", t)
    s0_arr = np.asarray(s0, dtype=float)
    if np.any(s0_arr <= 0):
        raise ValueError("s0 must be > 0")
    return s0_arr * np.exp((mu - 0.5 * sigma**2) * t + sigma * np.asarray(w_t, dtype=float))


def gbm_expected_price(s0: float, mu: float, t: float) -> float:
    """E[S_t] = S0 * exp(mu t).

    >>> round(gbm_expected_price(100, 0.1, 1.0), 4)
    110.5171
    """
    if s0 <= 0:
        raise ValueError("s0 must be > 0")
    _check_nonneg("t", t)
    return float(s0 * math.exp(mu * t))


def simulate_gbm(
    s0: float, mu: float, sigma: float, t: float, n_steps: int,
    n_paths: int = 1, seed: Optional[int] = None,
) -> np.ndarray:
    """Simulate GBM paths with the exact discretisation. Shape (n_paths, n_steps + 1).

    >>> bool((simulate_gbm(100, 0.05, 0.2, 1.0, 50, 4, seed=0) > 0).all())
    True
    """
    if s0 <= 0:
        raise ValueError("s0 must be > 0")
    _check_nonneg("sigma", sigma)
    dw = brownian_increments(n_steps, t, n_paths, seed)
    dt = t / n_steps
    log_inc = (mu - 0.5 * sigma**2) * dt + sigma * dw
    out = np.empty((n_paths, n_steps + 1))
    out[:, 0] = s0
    out[:, 1:] = s0 * np.exp(np.cumsum(log_inc, axis=1))
    return out


def gbm_log_drift(mu: float, sigma: float) -> float:
    """Drift of ln S: mu - sigma^2 / 2 (the typical growth rate).

    >>> round(gbm_log_drift(0.10, 0.20), 4)
    0.08
    """
    _check_nonneg("sigma", sigma)
    return float(mu - 0.5 * sigma**2)


def volatility_drag(sigma: float) -> float:
    """Volatility drag: sigma^2 / 2 per year, the gap between the average
    return mu and the compounded (log) growth.

    >>> round(volatility_drag(0.20), 4)
    0.02
    """
    _check_nonneg("sigma", sigma)
    return float(0.5 * sigma**2)


# ---------------------------------------------------------------- 6.4 Ito

def ito_drift(
    f_t: ArrayLike, f_x: ArrayLike, f_xx: ArrayLike, mu: ArrayLike, sigma: ArrayLike
) -> np.ndarray:
    """Drift of df under dX = mu dt + sigma dW: f_t + mu f_x + 1/2 sigma^2 f_xx.

    Here mu and sigma are the absolute drift and diffusion of X.

    >>> float(ito_drift(0.0, 1.0, 0.0, 0.1, 0.2))
    0.1
    """
    sig = np.asarray(sigma, dtype=float)
    if np.any(sig < 0):
        raise ValueError("sigma must be >= 0")
    return (np.asarray(f_t, dtype=float) + np.asarray(mu, dtype=float) * np.asarray(f_x, dtype=float)
            + 0.5 * sig**2 * np.asarray(f_xx, dtype=float))


def ito_diffusion(f_x: ArrayLike, sigma: ArrayLike) -> np.ndarray:
    """Coefficient of dW in df: sigma * f_x.

    >>> float(ito_diffusion(2.0, 0.5))
    1.0
    """
    sig = np.asarray(sigma, dtype=float)
    if np.any(sig < 0):
        raise ValueError("sigma must be >= 0")
    return sig * np.asarray(f_x, dtype=float)


def ito_log_drift(mu: float, sigma: float) -> float:
    """Ito applied to f = ln S for dS = mu S dt + sigma S dW.
    With f_x = 1/S, f_xx = -1/S^2 the drift of d(ln S) is mu - sigma^2/2.

    >>> round(ito_log_drift(0.10, 0.20), 4)
    0.08
    """
    _check_nonneg("sigma", sigma)
    # absolute drift mu*S, absolute diffusion sigma*S, evaluated at S = 1 (scale free)
    return float(ito_drift(0.0, 1.0, -1.0, mu, sigma))


# ---------------------------------------------------------------- 6.5 Martingales / ruin

def gamblers_ruin_win_probability(start: float, target: float) -> float:
    """Fair game, stop at 0 or target: P(reach target) = start / target.

    >>> gamblers_ruin_win_probability(30, 100)
    0.3
    """
    if target <= 0:
        raise ValueError("target must be > 0")
    if start < 0 or start > target:
        raise ValueError("start must be in [0, target]")
    return float(start / target)


def gamblers_ruin_unfair(start: int, target: int, p: float) -> float:
    """P(reach target before 0) for +1/-1 bets with win probability p.
    Equals start/target when p = 0.5.

    >>> round(gamblers_ruin_unfair(30, 100, 0.5), 4)
    0.3
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if target <= 0 or start < 0 or start > target:
        raise ValueError("need 0 <= start <= target and target > 0")
    if start == 0:
        return 0.0
    if start == target:
        return 1.0
    if p == 0.5:
        return start / target
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0
    r = (1 - p) / p
    if r > 1:
        # same value rewritten with s = 1/r < 1 so r**target cannot overflow
        s = p / (1 - p)
        return float(s**(target - start) * (1 - s**start) / (1 - s**target))
    return float((1 - r**start) / (1 - r**target))


def simulate_gamblers_ruin(
    start: int, target: int, p: float = 0.5, n_paths: int = 10000,
    seed: Optional[int] = None,
) -> float:
    """Monte Carlo estimate of P(reach target before 0) with +1/-1 bets.

    >>> 0.2 < simulate_gamblers_ruin(30, 100, 0.5, 2000, seed=0) < 0.4
    True
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if target <= 0 or start < 0 or start > target or n_paths < 1:
        raise ValueError("need 0 <= start <= target, target > 0, n_paths >= 1")
    rng = _rng(seed)
    pos = np.full(n_paths, float(start))
    active = (pos > 0) & (pos < target)
    while active.any():
        step = np.where(rng.random(n_paths) < p, 1.0, -1.0)
        pos = np.where(active, pos + step, pos)
        active = (pos > 0) & (pos < target)
    return float(np.mean(pos >= target))


def doubling_strategy_ruin_probability(
    bankroll: float, first_bet: float = 1.0, p: float = 0.5
) -> float:
    """Probability that a double-after-loss strategy hits a bankroll it cannot
    cover: losing streaks of length k where first_bet * (2^k - 1) > bankroll.
    Each round ends with a win (+first_bet) or a wipe-out; in a fair game the
    expected profit stays 0 (martingale), the rare wipe-out cancels the small wins.

    Returns the chance that one round ends in wipe-out.

    >>> round(doubling_strategy_ruin_probability(1023, 1.0, 0.5), 6)
    0.000977
    """
    if bankroll <= 0 or first_bet <= 0:
        raise ValueError("bankroll and first_bet must be > 0")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    # k = largest number of straight losses the bankroll pays for:
    # first_bet * (2^k - 1) <= bankroll. Ruin = k losses in a row = (1-p)^k.
    k = int(math.floor(math.log2(bankroll / first_bet + 1.0) + 1e-12))
    return float((1.0 - p) ** k)
