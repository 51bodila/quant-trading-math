"""Level 3 · Linear algebra: how everything moves together.

Tools used in the industry: numpy.linalg, scikit-learn.
Everything here uses only numpy.

Formulas covered:
    3.1 Covariance matrix      Sigma_ij = Cov(r_i, r_j)
    3.2 Portfolio variance     var_p = w' Sigma w
    3.3 Eigenvalues and PCA    Sigma = Q Lambda Q', share_k = lambda_k / sum(lambda)
    3.4 Inverse and conditioning  kappa = lambda_max / lambda_min
    3.5 Shrinkage              Sigma_hat = delta F + (1 - delta) S
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = [
    "covariance_matrix",
    "covariance_from_vols_corr",
    "is_positive_semidefinite",
    "portfolio_variance",
    "portfolio_volatility",
    "two_asset_volatility",
    "eigen_decomposition",
    "pca_explained_variance",
    "pca_components",
    "condition_number",
    "min_variance_weights",
    "scaled_identity_target",
    "constant_correlation_target",
    "shrink_covariance",
    "ledoit_wolf_intensity",
    "ledoit_wolf_covariance",
]


def _as_matrix(m, name: str = "matrix") -> np.ndarray:
    a = np.asarray(m, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"{name} must be a square 2-D array")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def _as_vector(v, name: str = "vector") -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


# ---------------------------------------------------------------- 3.1
def covariance_matrix(returns, ddof: int = 1) -> np.ndarray:
    """Sample covariance matrix of asset returns.

    Args:
        returns: array of shape (T, N): T observations of N assets.
        ddof: 1 for the unbiased estimator (default), 0 for the plain mean.

    Returns:
        (N, N) symmetric matrix, Sigma_ij = Cov(r_i, r_j).

    >>> covariance_matrix([[1, 2], [2, 4], [3, 6]]).round(2).tolist()
    [[1.0, 2.0], [2.0, 4.0]]
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2:
        raise ValueError("returns must be 2-D with shape (T, N)")
    if r.shape[0] - ddof < 1:
        raise ValueError("need more observations than ddof")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns must be finite")
    x = r - r.mean(axis=0)
    return x.T @ x / (r.shape[0] - ddof)


def covariance_from_vols_corr(vols, corr) -> np.ndarray:
    """Build Sigma from volatilities and a correlation matrix: D R D.

    >>> covariance_from_vols_corr([0.2, 0.2], [[1, 0.5], [0.5, 1]]).round(4).tolist()
    [[0.04, 0.02], [0.02, 0.04]]
    """
    v = _as_vector(vols, "vols")
    c = _as_matrix(corr, "corr")
    if c.shape[0] != v.size:
        raise ValueError("vols and corr size mismatch")
    if np.any(v < 0):
        raise ValueError("volatilities must be non-negative")
    if np.any(np.abs(c) > 1 + 1e-12) or not np.allclose(c, c.T):
        raise ValueError("corr must be symmetric with entries in [-1, 1]")
    return c * np.outer(v, v)


def is_positive_semidefinite(sigma, tol: float = 1e-10) -> bool:
    """True if the symmetric matrix has no eigenvalue below -tol.

    A covariance matrix must pass: w' Sigma w is a variance, so it cannot be negative.

    >>> is_positive_semidefinite([[1, 0.5], [0.5, 1]])
    True
    >>> is_positive_semidefinite([[1, 2], [2, 1]])
    False
    """
    s = _as_matrix(sigma, "sigma")
    if not np.allclose(s, s.T, atol=1e-10):
        return False
    return bool(np.linalg.eigvalsh(s).min() >= -tol)


# ---------------------------------------------------------------- 3.2
def portfolio_variance(weights, sigma) -> float:
    """Portfolio variance w' Sigma w.

    >>> round(portfolio_variance([0.5, 0.5], [[0.04, 0.02], [0.02, 0.04]]), 4)
    0.03
    """
    w = _as_vector(weights, "weights")
    s = _as_matrix(sigma, "sigma")
    if s.shape[0] != w.size:
        raise ValueError("weights and sigma size mismatch")
    var = float(w @ s @ w)
    if var < -1e-12:
        raise ValueError("sigma is not positive semi-definite")
    return max(var, 0.0)


def portfolio_volatility(weights, sigma) -> float:
    """Portfolio volatility sqrt(w' Sigma w).

    >>> round(portfolio_volatility([0.5, 0.5], [[0.04, 0.02], [0.02, 0.04]]), 3)
    0.173
    """
    return float(np.sqrt(portfolio_variance(weights, sigma)))


def two_asset_volatility(w1: float, vol1: float, vol2: float, rho: float) -> float:
    """Volatility of a two-asset portfolio with weights w1 and 1 - w1.

    >>> round(two_asset_volatility(0.5, 0.2, 0.2, 0.5), 3)
    0.173
    """
    if vol1 < 0 or vol2 < 0:
        raise ValueError("volatility must be non-negative")
    if not -1 <= rho <= 1:
        raise ValueError("rho must be in [-1, 1]")
    w2 = 1.0 - w1
    var = (w1 * vol1) ** 2 + (w2 * vol2) ** 2 + 2 * w1 * w2 * rho * vol1 * vol2
    return float(np.sqrt(max(var, 0.0)))


# ---------------------------------------------------------------- 3.3
def eigen_decomposition(sigma) -> Tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending) and eigenvectors (columns) of a symmetric matrix.

    Sigma = Q diag(lam) Q'.

    >>> lam, q = eigen_decomposition([[2, 0], [0, 1]])
    >>> lam.tolist()
    [2.0, 1.0]
    """
    s = _as_matrix(sigma, "sigma")
    if not np.allclose(s, s.T, atol=1e-10):
        raise ValueError("sigma must be symmetric")
    lam, q = np.linalg.eigh(s)
    order = np.argsort(lam)[::-1]
    return lam[order], q[:, order]


def pca_explained_variance(sigma) -> np.ndarray:
    """Share of total variance of each principal component: lambda_k / sum(lambda).

    >>> pca_explained_variance([[1, 0.5], [0.5, 1]]).round(2).tolist()
    [0.75, 0.25]
    """
    lam, _ = eigen_decomposition(sigma)
    lam = np.clip(lam, 0.0, None)
    total = lam.sum()
    if total <= 0:
        raise ValueError("total variance must be positive")
    return lam / total


def pca_components(sigma, k: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Top-k principal components: (shares, loadings).

    loadings has shape (N, k); the sign is fixed so each column sums to >= 0.

    >>> shares, load = pca_components([[1, 0.5], [0.5, 1]], 1)
    >>> round(float(shares[0]), 2)
    0.75
    """
    lam, q = eigen_decomposition(sigma)
    n = lam.size
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and N")
    shares = pca_explained_variance(sigma)[:k]
    load = q[:, :k].copy()
    for j in range(k):
        if load[:, j].sum() < 0:
            load[:, j] = -load[:, j]
    return shares, load


# ---------------------------------------------------------------- 3.4
def condition_number(sigma) -> float:
    """kappa = lambda_max / lambda_min of a symmetric matrix.

    Returns inf if the matrix is singular. A large kappa means the inverse
    amplifies small errors in the data by about kappa.

    >>> round(condition_number([[1, 0.99], [0.99, 1]]), 1)
    199.0
    """
    lam = np.linalg.eigvalsh(_as_matrix(sigma, "sigma"))
    lo, hi = lam.min(), lam.max()
    if hi <= 0:
        raise ValueError("matrix must have a positive eigenvalue")
    if lo <= 1e-12 * hi:
        return float("inf")
    return float(hi / lo)


def min_variance_weights(sigma) -> np.ndarray:
    """Fully-invested minimum variance weights: Sigma^-1 1 / (1' Sigma^-1 1).

    These are the raw optimizer weights that explode when Sigma is ill-conditioned.

    >>> min_variance_weights([[0.04, 0], [0, 0.04]]).tolist()
    [0.5, 0.5]
    """
    s = _as_matrix(sigma, "sigma")
    if not np.isfinite(condition_number(s)):
        raise ValueError("sigma is singular")
    x = np.linalg.solve(s, np.ones(s.shape[0]))
    return x / x.sum()


# ---------------------------------------------------------------- 3.5
def scaled_identity_target(sample) -> np.ndarray:
    """Target F = mean variance * identity (the Ledoit-Wolf 2004 target).

    >>> scaled_identity_target([[2, 1], [1, 4]]).tolist()
    [[3.0, 0.0], [0.0, 3.0]]
    """
    s = _as_matrix(sample, "sample")
    return np.eye(s.shape[0]) * np.trace(s) / s.shape[0]


def constant_correlation_target(sample) -> np.ndarray:
    """Target F: same variances as S, every pair has the average correlation.

    >>> constant_correlation_target([[1, 0.2], [0.2, 1]]).round(2).tolist()
    [[1.0, 0.2], [0.2, 1.0]]
    """
    s = _as_matrix(sample, "sample")
    n = s.shape[0]
    sd = np.sqrt(np.diag(s))
    if np.any(sd <= 0):
        raise ValueError("variances must be positive")
    corr = s / np.outer(sd, sd)
    if n == 1:
        return s.copy()
    rbar = (corr.sum() - n) / (n * (n - 1))
    f = rbar * np.outer(sd, sd)
    np.fill_diagonal(f, np.diag(s))
    return f


def shrink_covariance(sample, target, delta: float) -> np.ndarray:
    """Sigma_hat = delta F + (1 - delta) S.

    >>> shrink_covariance([[1, 0.8], [0.8, 1]], [[1, 0], [0, 1]], 0.5).tolist()
    [[1.0, 0.4], [0.4, 1.0]]
    """
    s = _as_matrix(sample, "sample")
    f = _as_matrix(target, "target")
    if s.shape != f.shape:
        raise ValueError("sample and target shapes differ")
    if not 0.0 <= delta <= 1.0:
        raise ValueError("delta must be in [0, 1]")
    return delta * f + (1.0 - delta) * s


def ledoit_wolf_intensity(returns) -> float:
    """Ledoit-Wolf (2004) shrinkage intensity toward the scaled identity.

    Uses the (T, N) returns. Returns delta in [0, 1]. Higher when there is
    little data relative to the number of assets.

    >>> import numpy as np
    >>> x = np.random.default_rng(0).normal(size=(30, 10))
    >>> 0.0 <= ledoit_wolf_intensity(x) <= 1.0
    True
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2 or r.shape[0] < 2:
        raise ValueError("returns must be 2-D with at least 2 rows")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns must be finite")
    t, n = r.shape
    x = r - r.mean(axis=0)
    s = x.T @ x / t
    mu = np.trace(s) / n
    d2 = np.sum((s - mu * np.eye(n)) ** 2) / n
    x2 = x ** 2
    b2 = (np.sum(x2.T @ x2) / t - np.sum(s ** 2)) / (n * t)
    b2 = min(b2, d2)
    if d2 <= 0:
        return 1.0
    return float(np.clip(b2 / d2, 0.0, 1.0))


def ledoit_wolf_covariance(returns) -> Tuple[np.ndarray, float]:
    """Ledoit-Wolf shrunk covariance (toward scaled identity) and its delta.

    >>> import numpy as np
    >>> x = np.random.default_rng(0).normal(size=(30, 10))
    >>> sig, delta = ledoit_wolf_covariance(x)
    >>> sig.shape
    (10, 10)
    """
    r = np.asarray(returns, dtype=float)
    delta = ledoit_wolf_intensity(r)
    s = covariance_matrix(r, ddof=0)
    return shrink_covariance(s, scaled_identity_target(s), delta), delta
