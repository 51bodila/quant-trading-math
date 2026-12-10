"""Level 4 · Calculus and optimization.

Tagline: find the best decision.

Five tools: Taylor expansion, gradient descent, Lagrange multipliers,
mean-variance weights and Jensen's inequality (volatility drag).
Depends only on numpy and scipy.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

__all__ = [
    "taylor_approx",
    "sqrt_taylor",
    "option_pnl_taylor",
    "gradient_descent",
    "gd_converges",
    "max_stable_learning_rate",
    "lagrange_max_product",
    "equality_constrained_quadratic",
    "mean_variance_weights",
    "mean_variance_weights_budget",
    "volatility_drag_growth",
    "jensen_gap",
    "round_trip_return",
]


# ---------------------------------------------------------------- 4.1 Taylor
def taylor_approx(f0, f1, f2, h):
    """Second-order Taylor: f(x+h) ~ f(x) + f'(x) h + 0.5 f''(x) h^2.

    Args: f0 = f(x), f1 = f'(x), f2 = f''(x), h = step (floats or arrays).
    Returns: the approximation of f(x+h).

    >>> round(taylor_approx(10.0, 0.05, -0.0025, 1.0), 4)
    10.0488
    """
    h = np.asarray(h, dtype=float)
    out = f0 + f1 * h + 0.5 * f2 * h**2
    return float(out) if np.ndim(out) == 0 else out


def sqrt_taylor(n: float, base: float) -> float:
    """Estimate sqrt(n) by Taylor expansion around a nearby point base**2.

    Args: n >= 0, base > 0 (a point whose square is near n).
    Returns: second-order estimate of sqrt(n).

    >>> round(sqrt_taylor(101, 10), 4)
    10.0499
    """
    if n < 0 or base <= 0:
        raise ValueError("n must be >= 0 and base > 0")
    x = base**2
    f0 = base
    f1 = 0.5 / base
    f2 = -0.25 / base**3
    return float(taylor_approx(f0, f1, f2, n - x))


def option_pnl_taylor(delta: float, gamma: float, theta: float, d_s, dt: float = 0.0):
    """Option P&L ~ delta*dS + 0.5*gamma*dS^2 + theta*dt.

    Args: greeks, price move d_s (float or array), time step dt (theta per unit dt).
    Returns: approximate P&L.

    >>> option_pnl_taylor(0.5, 0.1, -0.02, 2.0, 1.0)
    1.18
    """
    d_s = np.asarray(d_s, dtype=float)
    out = delta * d_s + 0.5 * gamma * d_s**2 + theta * dt
    return round(float(out), 12) if np.ndim(out) == 0 else out


# ------------------------------------------------------- 4.2 Gradient descent
def gradient_descent(
    grad: Callable[[np.ndarray], np.ndarray],
    theta0,
    lr: float,
    n_steps: int = 100,
    tol: float = 0.0,
) -> np.ndarray:
    """Plain gradient descent: theta <- theta - lr * grad(theta).

    Args: grad function, start theta0, learning rate lr > 0, steps, stop tol on step size.
    Returns: final theta (array; 0-d inputs return a 1-element array).

    >>> float(gradient_descent(lambda t: 2 * t, [1.0], 0.1, 50)[0]) < 1e-3
    True
    """
    if lr <= 0:
        raise ValueError("lr must be positive")
    if n_steps < 0:
        raise ValueError("n_steps must be >= 0")
    theta = np.atleast_1d(np.asarray(theta0, dtype=float)).copy()
    for _ in range(n_steps):
        step = lr * np.asarray(grad(theta), dtype=float)
        theta = theta - step
        if tol > 0 and np.max(np.abs(step)) < tol:
            break
    return theta


def max_stable_learning_rate(curvature: float) -> float:
    """Largest lr for which descent converges on a quadratic with Hessian = curvature: 2/curvature.

    >>> max_stable_learning_rate(2.0)
    1.0
    """
    if curvature <= 0:
        raise ValueError("curvature must be positive")
    return 2.0 / curvature


def gd_converges(lr: float, curvature: float) -> bool:
    """True if gradient descent converges on L = 0.5*curvature*theta^2.

    Each step multiplies theta by (1 - lr*curvature); it shrinks only if |.| < 1.

    >>> gd_converges(0.5, 2.0), gd_converges(1.5, 2.0)
    (True, False)
    """
    if lr <= 0 or curvature <= 0:
        raise ValueError("lr and curvature must be positive")
    return abs(1.0 - lr * curvature) < 1.0


# ------------------------------------------------------ 4.3 Lagrange multipliers
def lagrange_max_product(total: float) -> tuple[float, float, float]:
    """Maximize x*y subject to x + y = total.

    Lagrange: y = lam, x = lam, so x = y = total/2.
    Returns: (x, y, max product).

    >>> lagrange_max_product(10.0)
    (5.0, 5.0, 25.0)
    """
    if total < 0:
        raise ValueError("total must be >= 0")
    x = total / 2.0
    return x, x, x * x


def equality_constrained_quadratic(Q, c, A, b):
    """Minimize 0.5 x'Qx - c'x subject to A x = b by solving the KKT system.

    Args: Q (n,n) symmetric positive definite, c (n,), A (m,n), b (m,).
    Returns: (x, lam) with Qx - c + A'lam = 0 and Ax = b.

    >>> x, lam = equality_constrained_quadratic([[2,0],[0,2]], [0,0], [[1,1]], [1])
    >>> [round(float(v), 3) for v in x]
    [0.5, 0.5]
    """
    Q = np.atleast_2d(np.asarray(Q, dtype=float))
    c = np.asarray(c, dtype=float)
    A = np.atleast_2d(np.asarray(A, dtype=float))
    b = np.atleast_1d(np.asarray(b, dtype=float))
    n, m = Q.shape[0], A.shape[0]
    if Q.shape != (n, n) or c.shape != (n,) or A.shape[1] != n or b.shape != (m,):
        raise ValueError("shape mismatch")
    if not np.allclose(Q, Q.T):
        raise ValueError("Q must be symmetric")
    K = np.block([[Q, A.T], [A, np.zeros((m, m))]])
    rhs = np.concatenate([c, b])
    try:
        sol = np.linalg.solve(K, rhs)
    except np.linalg.LinAlgError as e:
        raise ValueError("KKT system is singular") from e
    return sol[:n], sol[n:]


# ------------------------------------------------------ 4.4 Mean-variance
def _check_cov(mu, cov):
    mu = np.asarray(mu, dtype=float)
    cov = np.atleast_2d(np.asarray(cov, dtype=float))
    n = mu.shape[0] if mu.ndim == 1 else -1
    if mu.ndim != 1 or cov.shape != (n, n):
        raise ValueError("mu must be (n,) and cov (n,n)")
    if not np.allclose(cov, cov.T):
        raise ValueError("cov must be symmetric")
    if np.min(np.linalg.eigvalsh(cov)) <= 0:
        raise ValueError("cov must be positive definite")
    return mu, cov


def mean_variance_weights(mu: Sequence[float], cov, gamma: float = 1.0) -> np.ndarray:
    """Markowitz weights w* = (1/gamma) * inv(Sigma) @ mu (no budget constraint).

    Args: expected returns mu (n,), covariance (n,n), risk aversion gamma > 0.
    Returns: weights (n,).

    >>> [round(float(w), 2) for w in mean_variance_weights([0.1], [[0.04]], 2.0)]
    [1.25]
    """
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    mu, cov = _check_cov(mu, cov)
    return np.linalg.solve(cov, mu) / gamma


def mean_variance_weights_budget(mu: Sequence[float], cov, gamma: float = 1.0) -> np.ndarray:
    """Mean-variance weights that sum to 1 (Lagrange on the budget).

    w = inv(S) (mu - lam*1) / gamma with lam chosen so sum(w) = 1.

    >>> [round(float(w), 2) for w in mean_variance_weights_budget([0.1, 0.1], [[0.04, 0], [0, 0.04]])]
    [0.5, 0.5]
    """
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    mu, cov = _check_cov(mu, cov)
    ones = np.ones_like(mu)
    s_mu = np.linalg.solve(cov, mu)
    s_1 = np.linalg.solve(cov, ones)
    lam = (ones @ s_mu - gamma) / (ones @ s_1)
    return (s_mu - lam * s_1) / gamma


# ------------------------------------------------------ 4.5 Convexity / Jensen
def volatility_drag_growth(mean, sigma):
    """Geometric growth ~ arithmetic mean - sigma^2/2.

    >>> round(volatility_drag_growth(0.10, 0.20), 4)
    0.08
    """
    sigma = np.asarray(sigma, dtype=float)
    if np.any(sigma < 0):
        raise ValueError("sigma must be >= 0")
    out = np.asarray(mean, dtype=float) - sigma**2 / 2.0
    return float(out) if np.ndim(out) == 0 else out


def jensen_gap(f: Callable[[np.ndarray], np.ndarray], samples) -> float:
    """E[f(X)] - f(E[X]) over samples. Non-negative for convex f.

    >>> jensen_gap(lambda x: x**2, [1.0, 3.0])
    1.0
    """
    x = np.asarray(samples, dtype=float)
    if x.size == 0:
        raise ValueError("samples must be non-empty")
    return float(np.mean(f(x)) - f(np.mean(x)))


def round_trip_return(*returns: float) -> float:
    """Compound a sequence of simple returns and return the total return.

    >>> round(round_trip_return(0.5, -0.5), 4)
    -0.25
    """
    if not returns:
        raise ValueError("need at least one return")
    arr = np.asarray(returns, dtype=float)
    if np.any(arr <= -1.0):
        raise ValueError("returns must be > -1")
    return float(np.prod(1.0 + arr) - 1.0)
