"""Level 8: portfolio and risk.

Tagline: how much to bet, how much you can lose.

Formulas: CAPM (8.1), Fama-French 3-factor (8.2), Sharpe ratio (8.3),
Kelly criterion (8.4), VaR, ES and drawdown (8.5).
"""
from __future__ import annotations

import math
from typing import Sequence, Union

import numpy as np
from scipy.stats import norm

ArrayLike = Union[float, Sequence[float], np.ndarray]

__all__ = [
    "beta",
    "capm_expected_return",
    "alpha",
    "ols_factor_loadings",
    "fama_french_expected_excess",
    "sharpe_ratio",
    "annualize_sharpe",
    "kelly_bet_fraction",
    "kelly_continuous",
    "parametric_var",
    "parametric_es",
    "max_drawdown",
]


def _arr(x: ArrayLike, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def beta(asset_returns: ArrayLike, market_returns: ArrayLike) -> float:
    """Beta = Cov(R_i, R_m) / Var(R_m).

    >>> round(beta([0.02, 0.04, 0.06], [0.01, 0.02, 0.03]), 6)
    2.0
    """
    a = _arr(asset_returns, "asset_returns")
    m = _arr(market_returns, "market_returns")
    if a.ndim != 1 or a.shape != m.shape or a.size < 2:
        raise ValueError("need two 1-D series of equal length >= 2")
    var_m = np.var(m, ddof=1)
    if var_m == 0:
        raise ValueError("market variance is zero")
    return float(np.cov(a, m, ddof=1)[0, 1] / var_m)


def capm_expected_return(beta_i: float, rf: float, market_return: float) -> float:
    """CAPM: E[R_i] = rf + beta * (E[R_m] - rf).

    >>> round(capm_expected_return(1.5, 0.03, 0.08), 4)
    0.105
    """
    return float(rf + beta_i * (market_return - rf))


def alpha(realized_return: float, beta_i: float, rf: float, market_return: float) -> float:
    """Alpha = realized return minus the CAPM expected return.

    >>> round(alpha(0.12, 1.5, 0.03, 0.08), 4)
    0.015
    """
    return float(realized_return - capm_expected_return(beta_i, rf, market_return))


def ols_factor_loadings(excess_returns: ArrayLike, factors: ArrayLike) -> np.ndarray:
    """OLS fit of R_i - rf = alpha + b*MKT + s*SMB + h*HML + eps.

    Args:
        excess_returns: shape (T,), asset return minus risk-free.
        factors: shape (T, k) (or (T,) for one factor), e.g. columns MKT, SMB, HML.
    Returns:
        array [alpha, b_1, ..., b_k].

    >>> f = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [2, 1, 0]]
    >>> y = [0.01 + 1.0*a + 0.5*b + 0.2*c for a, b, c in f]
    >>> [round(float(v), 6) for v in ols_factor_loadings(y, f)]
    [0.01, 1.0, 0.5, 0.2]
    """
    y = _arr(excess_returns, "excess_returns")
    x = _arr(factors, "factors")
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim != 1 or x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("shapes must be (T,) and (T, k)")
    if y.shape[0] <= x.shape[1] + 1:
        raise ValueError("need more observations than parameters")
    design = np.column_stack([np.ones(y.shape[0]), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return coef


def fama_french_expected_excess(
    alpha_i: float, b: float, s: float, h: float, mkt: float, smb: float, hml: float
) -> float:
    """Model excess return: alpha + b*MKT + s*SMB + h*HML (error term has mean 0).

    >>> round(fama_french_expected_excess(0.0, 1.0, 0.5, 0.3, 0.06, 0.02, 0.03), 4)
    0.079
    """
    return float(alpha_i + b * mkt + s * smb + h * hml)


def sharpe_ratio(returns: ArrayLike, rf: float = 0.0) -> float:
    """Sharpe ratio = mean(R - rf) / std(R) (sample std, per period).

    >>> round(sharpe_ratio([0.02, 0.0, 0.01, 0.03]), 4)
    1.1619
    """
    r = _arr(returns, "returns")
    if r.ndim != 1 or r.size < 2:
        raise ValueError("need a 1-D series of length >= 2")
    sd = np.std(r, ddof=1)
    if sd == 0:
        raise ValueError("zero volatility: Sharpe undefined")
    return float((np.mean(r) - rf) / sd)


def annualize_sharpe(sr_period: float, periods_per_year: float = 252) -> float:
    """SR_year = SR_period * sqrt(periods per year).

    >>> round(annualize_sharpe(0.1), 2)
    1.59
    """
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return float(sr_period * math.sqrt(periods_per_year))


def kelly_bet_fraction(p: float, b: float = 1.0) -> float:
    """Kelly for a bet: f* = (b*p - q) / b with q = 1 - p, b = net odds.

    Negative result means no edge (do not bet).

    >>> round(kelly_bet_fraction(0.55, 1.0), 4)
    0.1
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if b <= 0:
        raise ValueError("b must be positive")
    return float((b * p - (1.0 - p)) / b)


def kelly_continuous(mu: float, rf: float, sigma: float) -> float:
    """Kelly leverage for a continuous asset: f* = (mu - rf) / sigma^2.

    >>> round(kelly_continuous(0.10, 0.02, 0.20), 4)
    2.0
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return float((mu - rf) / sigma**2)


def parametric_var(sigma: float, value: float, confidence: float = 0.95) -> float:
    """Normal VaR = z * sigma * V (z = 1.645 at 95%; exact quantile used).

    >>> round(parametric_var(0.02, 1_000_000, 0.95), -2)
    32900.0
    """
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if value < 0:
        raise ValueError("value must be non-negative")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    return float(norm.ppf(confidence) * sigma * value)


def parametric_es(sigma: float, value: float, confidence: float = 0.95) -> float:
    """Normal expected shortfall = sigma * phi(z) / (1 - c) * V.

    >>> round(parametric_es(0.02, 1_000_000, 0.95), -2)
    41300.0
    """
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if value < 0:
        raise ValueError("value must be non-negative")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    z = norm.ppf(confidence)
    return float(sigma * norm.pdf(z) / (1.0 - confidence) * value)


def max_drawdown(equity: ArrayLike) -> float:
    """Largest peak-to-trough fall of an equity curve, as a positive fraction.

    >>> round(max_drawdown([100, 120, 90, 110, 80, 130]), 4)
    0.3333
    """
    e = _arr(equity, "equity")
    if e.ndim != 1 or e.size < 1:
        raise ValueError("need a non-empty 1-D equity curve")
    if np.any(e <= 0):
        raise ValueError("equity values must be positive")
    peaks = np.maximum.accumulate(e)
    return float(np.max((peaks - e) / peaks))
