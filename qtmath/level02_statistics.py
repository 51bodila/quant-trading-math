"""Level 2 · Statistics

Tagline: is it real or is it noise?

Standard error, the t-stat of a Sharpe ratio, OLS regression,
correlation and R squared, and the multiple testing problem.
Depends only on numpy and scipy.
"""
from __future__ import annotations

import math
from typing import Sequence, Union

import numpy as np
from scipy import stats

ArrayLike = Union[float, Sequence[float], np.ndarray]

__all__ = [
    "standard_error",
    "sample_standard_error",
    "required_sample_size",
    "sharpe_t_stat",
    "sharpe_p_value",
    "periods_for_t_stat",
    "ols_beta",
    "ols_beta_one_variable",
    "ols_fit",
    "correlation",
    "r_squared",
    "prob_at_least_one_false_win",
    "bonferroni_alpha",
    "tests_for_false_win_prob",
    "expected_false_wins",
]


def _as_1d(x: ArrayLike, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional")
    if a.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


# ---------------------------------------------------------------- 2.1

def standard_error(sigma: ArrayLike, n: ArrayLike) -> Union[float, np.ndarray]:
    """Standard error of a mean: SE = sigma / sqrt(n).

    Args:
        sigma: standard deviation of one observation (>= 0).
        n: number of observations (> 0).
    Returns:
        The uncertainty of the average.

    >>> round(standard_error(0.02, 100), 4)
    0.002
    >>> standard_error(1.0, 400) / standard_error(1.0, 100)  # 4x data, half the error
    0.5
    """
    s = np.asarray(sigma, dtype=float)
    k = np.asarray(n, dtype=float)
    if np.any(s < 0):
        raise ValueError("sigma must be >= 0")
    if np.any(k <= 0):
        raise ValueError("n must be > 0")
    out = s / np.sqrt(k)
    return float(out) if out.ndim == 0 else out


def sample_standard_error(x: ArrayLike) -> float:
    """Standard error of the mean of a sample (uses ddof=1).

    >>> round(sample_standard_error([1, 2, 3, 4, 5]), 4)
    0.7071
    """
    a = _as_1d(x, "x")
    if a.size < 2:
        raise ValueError("need at least 2 observations")
    return float(a.std(ddof=1) / math.sqrt(a.size))


def required_sample_size(sigma: float, target_se: float) -> float:
    """Observations needed so that sigma / sqrt(n) equals target_se.

    >>> required_sample_size(1.0, 0.05)
    400.0
    """
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if target_se <= 0:
        raise ValueError("target_se must be > 0")
    return float((sigma / target_se) ** 2)


# ---------------------------------------------------------------- 2.2

def sharpe_t_stat(sharpe: ArrayLike, periods: ArrayLike) -> Union[float, np.ndarray]:
    """t-stat of a Sharpe ratio: t ~ SR * sqrt(T).

    SR and T must use the same period units (monthly SR with months,
    annual SR with years).

    >>> round(sharpe_t_stat(0.2, 36), 2)
    1.2
    >>> sharpe_t_stat(1.0, 4)
    2.0
    """
    sr = np.asarray(sharpe, dtype=float)
    t = np.asarray(periods, dtype=float)
    if np.any(t <= 0):
        raise ValueError("periods must be > 0")
    out = sr * np.sqrt(t)
    return float(out) if out.ndim == 0 else out


def sharpe_t_stat_autocorr(returns: ArrayLike, max_lag: int | None = None) -> float:
    """Sharpe t-stat with Lo (2002) autocorrelation-adjusted standard error.

    Lo's iid standard error ignores serial correlation, which inflates t for
    trending (positively autocorrelated) returns. Here
    t = SR * sqrt(T) / eta, eta = sqrt(1 + 2 * sum_{k=1..q} (1 - k/(q+1)) rho_k),
    with sample autocorrelations rho_k and Bartlett weights (keeps eta positive).
    Positive autocorrelation gives eta > 1 and a smaller t than ``sharpe_t_stat``.
    SR is per period (mean / sample std).

    Args:
        returns: per-period returns.
        max_lag: q, number of autocorrelation lags (default int(T ** (1/3))).

    >>> r = 0.01 + 0.02 * np.sin(np.arange(60) / 3.0)  # smooth, trending returns
    >>> sharpe_t_stat_autocorr(r) < sharpe_t_stat(r.mean() / r.std(ddof=1), r.size)
    True
    """
    r = np.asarray(returns, dtype=float).ravel()
    T = r.size
    if T < 3:
        raise ValueError("need at least 3 returns")
    sd = r.std(ddof=1)
    if sd == 0:
        raise ValueError("returns have zero variance")
    eta = math.sqrt(_bartlett_variance_ratio(r, max_lag))
    return float(r.mean() / sd * math.sqrt(T) / eta)


def _bartlett_variance_ratio(r: np.ndarray, max_lag: int | None = None) -> float:
    """Long-run / one-period variance for nonconstant returns, with Bartlett weights."""
    T = r.size
    q = int(T ** (1.0 / 3.0)) if max_lag is None else int(max_lag)
    if q < 0 or q >= T:
        raise ValueError("max_lag must be in [0, T-1]")
    d = r - r.mean()
    denom = float(d @ d)
    acc = 0.0
    for k in range(1, q + 1):
        rho = float(d[k:] @ d[:-k]) / denom
        acc += (1.0 - k / (q + 1.0)) * rho
    return max(1.0 + 2.0 * acc, 1e-12)


def sharpe_p_value(sharpe: float, periods: float, two_sided: bool = True) -> float:
    """Normal-approximation p-value for a Sharpe t-stat.

    >>> round(sharpe_p_value(1.0, 4), 4)
    0.0455
    """
    t = sharpe_t_stat(sharpe, periods)
    p = float(stats.norm.sf(abs(t)))
    return min(1.0, 2 * p) if two_sided else float(stats.norm.sf(t))


def periods_for_t_stat(sharpe: float, t_target: float = 2.0) -> float:
    """Periods needed for a given Sharpe to reach t_target: T = (t / SR)^2.

    >>> periods_for_t_stat(1.0, 2.0)
    4.0
    """
    if sharpe <= 0:
        raise ValueError("sharpe must be > 0")
    if t_target < 0:
        raise ValueError("t_target must be >= 0")
    return float((t_target / sharpe) ** 2)


# ---------------------------------------------------------------- 2.3

def ols_beta(X: ArrayLike, y: ArrayLike, add_intercept: bool = False) -> np.ndarray:
    """OLS weights beta = (X'X)^-1 X'y, solved with least squares.

    Args:
        X: (n,) or (n, k) regressors.
        y: (n,) target.
        add_intercept: prepend a column of ones (first coefficient is the intercept).
    Returns:
        Array of coefficients.

    >>> x = [1, 2, 3, 4]; y = [2, 4, 6, 8]
    >>> [round(float(b), 6) for b in ols_beta(x, y)]
    [2.0]
    """
    A = np.asarray(X, dtype=float)
    yy = _as_1d(y, "y")
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim != 2:
        raise ValueError("X must be 1-d or 2-d")
    if A.shape[0] != yy.size:
        raise ValueError("X and y must have the same number of rows")
    if not np.all(np.isfinite(A)):
        raise ValueError("X must be finite")
    if add_intercept:
        A = np.column_stack([np.ones(A.shape[0]), A])
    if A.shape[0] < A.shape[1]:
        raise ValueError("need at least as many rows as columns")
    beta, *_ = np.linalg.lstsq(A, yy, rcond=None)
    return beta


def ols_beta_one_variable(x: ArrayLike, y: ArrayLike) -> float:
    """One-variable slope: beta = Cov(x, y) / Var(x).

    >>> round(ols_beta_one_variable([1, 2, 3, 4], [2, 4, 6, 8]), 6)
    2.0
    """
    a = _as_1d(x, "x")
    b = _as_1d(y, "y")
    if a.size != b.size:
        raise ValueError("x and y must have the same length")
    if a.size < 2:
        raise ValueError("need at least 2 observations")
    var = np.var(a, ddof=1)
    if var == 0:
        raise ValueError("x has zero variance")
    return float(np.cov(a, b, ddof=1)[0, 1] / var)


def ols_fit(x: ArrayLike, y: ArrayLike) -> tuple[float, float, float]:
    """Fit y = alpha + beta x. Returns (alpha, beta, r_squared).

    >>> a, b, r2 = ols_fit([1, 2, 3, 4], [3, 5, 7, 9])
    >>> round(a, 6), round(b, 6), round(r2, 6)
    (1.0, 2.0, 1.0)
    """
    beta = ols_beta_one_variable(x, y)
    a = _as_1d(x, "x")
    b = _as_1d(y, "y")
    alpha = float(b.mean() - beta * a.mean())
    pred = alpha + beta * a
    return alpha, beta, r_squared(b, pred)


# ---------------------------------------------------------------- 2.4

def correlation(x: ArrayLike, y: ArrayLike) -> float:
    """Pearson correlation rho = Cov(X, Y) / (sigma_x sigma_y).

    >>> round(correlation([1, 2, 3], [2, 4, 6]), 6)
    1.0
    >>> round(correlation([-2, -1, 0, 1, 2], [4, 1, 0, 1, 4]), 6)  # Corr(X, X^2) = 0
    0.0
    """
    a = _as_1d(x, "x")
    b = _as_1d(y, "y")
    if a.size != b.size:
        raise ValueError("x and y must have the same length")
    if a.size < 2:
        raise ValueError("need at least 2 observations")
    da = a - a.mean()
    db = b - b.mean()
    denom = math.sqrt(float(da @ da) * float(db @ db))
    if denom == 0:
        raise ValueError("zero variance: correlation is undefined")
    return float(da @ db / denom)


def r_squared(y: ArrayLike, y_pred: ArrayLike) -> float:
    """R^2 = 1 - SS_res / SS_tot.

    >>> r_squared([1, 2, 3], [1, 2, 3])
    1.0
    """
    a = _as_1d(y, "y")
    p = _as_1d(y_pred, "y_pred")
    if a.size != p.size:
        raise ValueError("y and y_pred must have the same length")
    ss_tot = float(((a - a.mean()) ** 2).sum())
    if ss_tot == 0:
        raise ValueError("y has zero variance: R^2 is undefined")
    ss_res = float(((a - p) ** 2).sum())
    return 1.0 - ss_res / ss_tot


# ---------------------------------------------------------------- 2.5

def prob_at_least_one_false_win(
    n_tests: ArrayLike, alpha: float = 0.05
) -> Union[float, np.ndarray]:
    """P(at least one false win) = 1 - (1 - alpha)^N.

    >>> round(prob_at_least_one_false_win(20, 0.05), 2)
    0.64
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    n = np.asarray(n_tests, dtype=float)
    if np.any(n < 0):
        raise ValueError("n_tests must be >= 0")
    out = 1.0 - (1.0 - alpha) ** n
    return float(out) if out.ndim == 0 else out


def bonferroni_alpha(alpha: float, n_tests: int) -> float:
    """Per-test threshold that keeps the family-wise error near alpha.

    >>> bonferroni_alpha(0.05, 20)
    0.0025
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if n_tests < 1:
        raise ValueError("n_tests must be >= 1")
    return alpha / n_tests


def tests_for_false_win_prob(target_prob: float, alpha: float = 0.05) -> float:
    """Number of tests at which P(>=1 false win) reaches target_prob.

    >>> round(tests_for_false_win_prob(0.5, 0.05), 1)
    13.5
    """
    if not 0.0 <= target_prob < 1.0:
        raise ValueError("target_prob must be in [0, 1)")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    return math.log(1.0 - target_prob) / math.log(1.0 - alpha)


def expected_false_wins(n_tests: float, alpha: float = 0.05) -> float:
    """Expected number of fake winners: N * alpha.

    >>> expected_false_wins(20, 0.05)
    1.0
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if n_tests < 0:
        raise ValueError("n_tests must be >= 0")
    return float(n_tests * alpha)
