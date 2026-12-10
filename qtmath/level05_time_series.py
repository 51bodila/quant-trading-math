"""Level 5: time series. Tagline: markets have memory, sometimes.

Formulas: log returns and volatility scaling (5.1), autocorrelation (5.2),
Augmented Dickey-Fuller stationarity test (5.3), cointegration spread and
half-life (5.4), GARCH(1,1) volatility (5.5).

Only numpy and scipy are used.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

__all__ = [
    "log_returns",
    "simple_returns",
    "annualize_vol",
    "deannualize_vol",
    "autocorrelation",
    "acf",
    "adf_statistic",
    "adf_test",
    "mackinnon_coint_crit",
    "coint_test",
    "hedge_ratio",
    "spread",
    "mean_reversion_speed",
    "half_life",
    "half_life_from_series",
    "garch_variance_path",
    "garch_next_variance",
    "garch_long_run_variance",
    "garch_forecast",
    "garch_neg_loglik",
]


def _arr(x, name: str = "x", min_len: int = 1) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        a = a.ravel()
    if a.size < min_len:
        raise ValueError(f"{name} needs at least {min_len} values")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or inf")
    return a


# ---------------------------------------------------------------- 5.1
def log_returns(prices) -> np.ndarray:
    """Log returns r_t = ln(P_t / P_{t-1}). They add up over time.

    >>> round(float(log_returns([100, 101])[0]), 5)
    0.00995
    """
    p = _arr(prices, "prices", 2)
    if np.any(p <= 0):
        raise ValueError("prices must be positive")
    return np.diff(np.log(p))


def simple_returns(prices) -> np.ndarray:
    """Simple returns P_t / P_{t-1} - 1.

    >>> round(float(simple_returns([100, 110])[0]), 6)
    0.1
    """
    p = _arr(prices, "prices", 2)
    if np.any(p <= 0):
        raise ValueError("prices must be positive")
    return p[1:] / p[:-1] - 1.0


def annualize_vol(sigma_daily, periods: int = 252):
    """Scale a per-period volatility to a year: sigma * sqrt(periods).

    >>> round(annualize_vol(0.01), 3)
    0.159
    """
    if periods <= 0:
        raise ValueError("periods must be positive")
    s = np.asarray(sigma_daily, dtype=float)
    if np.any(s < 0):
        raise ValueError("volatility cannot be negative")
    out = s * math.sqrt(periods)
    return float(out) if out.ndim == 0 else out


def deannualize_vol(sigma_annual, periods: int = 252):
    """Inverse of annualize_vol: sigma / sqrt(periods).

    >>> round(deannualize_vol(0.1587), 4)
    0.01
    """
    if periods <= 0:
        raise ValueError("periods must be positive")
    s = np.asarray(sigma_annual, dtype=float)
    if np.any(s < 0):
        raise ValueError("volatility cannot be negative")
    out = s / math.sqrt(periods)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------- 5.2
def autocorrelation(x, lag: int = 1) -> float:
    """Lag-k autocorrelation (standard ACF estimator, demeaned, divided by variance).

    Positive means momentum, negative means mean reversion.

    >>> round(autocorrelation([1, -1, 1, -1, 1, -1], 1), 3)
    -0.833
    """
    a = _arr(x, "x", 2)
    if not isinstance(lag, (int, np.integer)) or lag < 0:
        raise ValueError("lag must be a non-negative integer")
    if lag >= a.size:
        raise ValueError("lag must be smaller than the series length")
    d = a - a.mean()
    den = float(np.dot(d, d))
    if den == 0.0:
        raise ValueError("series has zero variance")
    if lag == 0:
        return 1.0
    return float(np.dot(d[lag:], d[:-lag]) / den)


def acf(x, nlags: int = 10) -> np.ndarray:
    """Autocorrelations for lags 0..nlags.

    >>> acf([1, 2, 3, 4, 5], 2).shape
    (3,)
    """
    a = _arr(x, "x", 2)
    if nlags < 0 or nlags >= a.size:
        raise ValueError("nlags must be in [0, len(x) - 1]")
    return np.array([autocorrelation(a, k) for k in range(nlags + 1)])


# ---------------------------------------------------------------- 5.3
# MacKinnon asymptotic critical values, regression with constant, no trend.
_ADF_CRIT = {"1%": -3.43, "5%": -2.86, "10%": -2.57}


def adf_statistic(y, lags: int = 0) -> float:
    """ADF t-statistic of gamma in  dy_t = a + gamma*y_{t-1} + sum phi_i dy_{t-i} + e_t.

    Args:
        y: series (levels, not returns).
        lags: number of lagged differences to include.
    Returns:
        t-statistic of gamma. More negative means stronger evidence of stationarity.

    >>> rng = np.random.default_rng(0); round(adf_statistic(np.cumsum(rng.normal(size=500))), 1) > -2.86
    True
    """
    a = _arr(y, "y", 10)
    if lags < 0:
        raise ValueError("lags must be >= 0")
    dy = np.diff(a)
    n = dy.size - lags
    if n < lags + 5:
        raise ValueError("series too short for this many lags")
    Y = dy[lags:]
    cols = [np.ones(n), a[lags: lags + n]]
    for i in range(1, lags + 1):
        cols.append(dy[lags - i: lags - i + n])
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    dof = n - X.shape[1]
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(X.T @ X)
    se = math.sqrt(cov[1, 1])
    if se == 0:
        raise ValueError("degenerate regression")
    return float(beta[1] / se)


def adf_test(y, lags: int = 0) -> Dict[str, object]:
    """ADF test with constant. Reject unit root (series is stationary) when stat < critical value.

    Returns dict: stat, crit (1%, 5%, 10%), stationary_5pct (bool).

    >>> rng = np.random.default_rng(1); adf_test(rng.normal(size=500))["stationary_5pct"]
    True
    """
    s = adf_statistic(y, lags)
    return {"stat": s, "crit": dict(_ADF_CRIT), "stationary_5pct": bool(s < _ADF_CRIT["5%"])}


# ---------------------------------------------------------------- 5.4
def hedge_ratio(log_a, log_b) -> Tuple[float, float]:
    """OLS fit ln A = c + beta ln B. Returns (beta, intercept).

    >>> b, c = hedge_ratio([1, 2, 3], [0.5, 1, 1.5]); round(b, 3)
    2.0
    """
    a = _arr(log_a, "log_a", 3)
    b = _arr(log_b, "log_b", 3)
    if a.size != b.size:
        raise ValueError("series must have equal length")
    vb = float(np.var(b))
    if vb == 0:
        raise ValueError("log_b has zero variance")
    beta = float(np.cov(a, b, bias=True)[0, 1] / vb)
    return beta, float(a.mean() - beta * b.mean())


def spread(price_a, price_b, beta: float | None = None) -> np.ndarray:
    """Spread s = ln A - beta ln B. If beta is None it is estimated by OLS.

    >>> spread([100, 100, 100], [100, 100, 100], beta=1.0).tolist()
    [0.0, 0.0, 0.0]
    """
    pa = _arr(price_a, "price_a", 3)
    pb = _arr(price_b, "price_b", 3)
    if pa.size != pb.size:
        raise ValueError("series must have equal length")
    if np.any(pa <= 0) or np.any(pb <= 0):
        raise ValueError("prices must be positive")
    la, lb = np.log(pa), np.log(pb)
    if beta is None:
        beta, _ = hedge_ratio(la, lb)
    return la - beta * lb


# MacKinnon (2010) response surface, Engle-Granger with N=2 variables and a
# constant: crit(T) = b0 + b1/T + b2/T^2 + b3/T^3  (same table as statsmodels).
_COINT_CRIT_2 = {
    "1%": (-3.89644, -10.9519, -22.527, 0.0),
    "5%": (-3.33613, -6.1101, -6.823, 0.0),
    "10%": (-3.04445, -4.2412, -2.720, 0.0),
}


def mackinnon_coint_crit(n_obs: int) -> Dict[str, float]:
    """MacKinnon (2010) finite-sample critical values for Engle-Granger, 2 variables, constant.

    Plain ADF values (-2.86 at 5%) are far too lenient for an OLS-fitted spread,
    because OLS picks the beta that makes the residual look as stationary as possible.

    >>> c = mackinnon_coint_crit(100); round(c["5%"], 2)
    -3.4
    >>> round(mackinnon_coint_crit(10**6)["5%"], 2)
    -3.34
    """
    if n_obs < 10:
        raise ValueError("n_obs must be at least 10")
    T = float(n_obs)
    return {k: float(b[0] + b[1] / T + b[2] / T ** 2 + b[3] / T ** 3)
            for k, b in _COINT_CRIT_2.items()}


def coint_test(log_a, log_b, lags: int = 0) -> Dict[str, object]:
    """Engle-Granger cointegration test: OLS ln A = c + beta ln B, then ADF on the residual
    judged against MacKinnon cointegration critical values (not ordinary ADF ones).

    Returns dict: stat, crit (1%, 5%, 10%), beta, cointegrated_5pct (bool).

    >>> rng = np.random.default_rng(3); b = np.cumsum(rng.normal(size=500))
    >>> coint_test(b + rng.normal(size=500), b)["cointegrated_5pct"]
    True
    """
    a = _arr(log_a, "log_a", 10)
    b = _arr(log_b, "log_b", 10)
    if a.size != b.size:
        raise ValueError("series must have equal length")
    beta, c = hedge_ratio(a, b)
    resid = a - beta * b - c
    stat = adf_statistic(resid, lags)
    crit = mackinnon_coint_crit(a.size)
    return {"stat": stat, "crit": crit, "beta": beta,
            "cointegrated_5pct": bool(stat < crit["5%"])}


def mean_reversion_speed(s) -> float:
    """lambda from  ds_t = lambda * s_{t-1} + c + e_t  (OLS). Negative means reverting.

    >>> s = 0.9 ** np.arange(50); round(mean_reversion_speed(s), 2)
    -0.1
    """
    a = _arr(s, "s", 5)
    ds = np.diff(a)
    lag = a[:-1]
    if np.var(lag) == 0:
        raise ValueError("series is constant")
    lam = float(np.cov(ds, lag, bias=True)[0, 1] / np.var(lag))
    return lam


def half_life(lam: float) -> float:
    """Half-life in bars of a spread with ds_t = lambda * s_{t-1} + e_t.

    Discrete truth: s_t = (1 + lambda) s_{t-1}, so the half-life is
    -ln 2 / ln(1 + lambda) for -1 < lambda < 0. The continuous-time shortcut
    -ln 2 / lambda is only close for small lambda (a series halving every bar,
    lambda = -0.5, has half-life exactly 1, not 1.386).
    For -2 < lambda <= -1 the spread flips sign each bar while shrinking; the
    half-life is then that of its amplitude, ln 2 / -ln|1 + lambda| (0 at
    lambda = -1). lambda >= 0 or lambda <= -2 is not mean-reverting: ValueError.

    >>> round(half_life(-0.05), 1)
    13.5
    >>> half_life(-0.5)
    1.0
    """
    if not lam < 0:
        raise ValueError("lambda must be negative for a mean-reverting spread")
    if lam <= -2:
        raise ValueError("lambda must be > -2 for a mean-reverting spread")
    if lam == -1:
        return 0.0
    return math.log(2.0) / -math.log(abs(1.0 + lam))


def half_life_from_series(s) -> float:
    """Estimate lambda from the spread, then return its half-life (inf if not reverting).

    >>> round(half_life_from_series(0.9 ** np.arange(50)), 1)
    6.6
    """
    lam = mean_reversion_speed(s)
    return half_life(lam) if -2 < lam < 0 else math.inf


def _check_garch(omega: float, alpha: float, beta: float) -> None:
    if omega <= 0 or alpha < 0 or beta < 0:
        raise ValueError("need omega > 0, alpha >= 0, beta >= 0")


def garch_next_variance(omega: float, alpha: float, beta: float,
                        eps_prev: float, var_prev: float) -> float:
    """sigma_t^2 = omega + alpha eps_{t-1}^2 + beta sigma_{t-1}^2.

    >>> round(garch_next_variance(0.1, 0.1, 0.8, 1.0, 1.0), 2)
    1.0
    """
    _check_garch(omega, alpha, beta)
    if var_prev < 0:
        raise ValueError("variance cannot be negative")
    return omega + alpha * eps_prev ** 2 + beta * var_prev


def garch_long_run_variance(omega: float, alpha: float, beta: float) -> float:
    """omega / (1 - alpha - beta). Requires alpha + beta < 1.

    >>> round(garch_long_run_variance(0.1, 0.1, 0.8), 6)
    1.0
    """
    _check_garch(omega, alpha, beta)
    if alpha + beta >= 1:
        raise ValueError("alpha + beta must be below 1 for a finite long-run variance")
    return omega / (1.0 - alpha - beta)


def garch_variance_path(returns, omega: float, alpha: float, beta: float,
                        init_var: float | None = None) -> np.ndarray:
    """Conditional variances sigma_t^2 for each return (residual eps_t = r_t, zero mean).

    path[0] = init_var (default: sample variance); path[t] uses r[t-1] and path[t-1].

    >>> garch_variance_path([0.0, 0.0], 0.1, 0.1, 0.8, init_var=1.0).round(2).tolist()
    [1.0, 0.9]
    """
    r = _arr(returns, "returns", 1)
    _check_garch(omega, alpha, beta)
    v = np.empty(r.size)
    v[0] = float(np.var(r)) if init_var is None else init_var
    if v[0] <= 0:
        raise ValueError("initial variance must be positive")
    for t in range(1, r.size):
        v[t] = omega + alpha * r[t - 1] ** 2 + beta * v[t - 1]
    return v


def garch_forecast(omega: float, alpha: float, beta: float,
                   var_now: float, horizon: int) -> np.ndarray:
    """Variance forecasts for steps 1..horizon given the one-step variance var_now.

    E[sigma_{t+h}^2] = V + (alpha+beta)^(h-1) (var_now - V), V = long-run variance.
    Step 1 equals var_now.

    >>> garch_forecast(0.1, 0.1, 0.8, 2.0, 2).round(2).tolist()
    [2.0, 1.9]
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    V = garch_long_run_variance(omega, alpha, beta)
    h = np.arange(horizon)
    return V + (alpha + beta) ** h * (var_now - V)


def garch_neg_loglik(params, returns) -> float:
    """Gaussian negative log-likelihood of GARCH(1,1). Pass to scipy.optimize.minimize to fit.

    params = (omega, alpha, beta).

    >>> garch_neg_loglik((0.1, 0.1, 0.8), [0.5, -0.5, 0.2]) > 0
    True
    """
    omega, alpha, beta = params
    _check_garch(omega, alpha, beta)
    r = _arr(returns, "returns", 2)
    v = garch_variance_path(r, omega, alpha, beta)
    return float(0.5 * np.sum(np.log(2 * np.pi * v) + r ** 2 / v))
