"""Level 7 · Derivatives: pricing the future.

Five formulas: Black-Scholes, put-call parity, the Greeks, implied volatility
and gamma P&L. Only numpy and scipy are used.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

__all__ = [
    "d1_d2",
    "black_scholes_call",
    "black_scholes_put",
    "put_from_call",
    "call_from_put",
    "parity_gap",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
    "implied_vol",
    "gamma_pnl",
    "breakeven_move",
]


def _check(S, K, T, sigma):
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    if np.any(S <= 0) or np.any(K <= 0):
        raise ValueError("S and K must be positive")
    if np.any(T <= 0):
        raise ValueError("T must be positive")
    if np.any(sigma <= 0):
        raise ValueError("sigma must be positive")
    return S, K, T, sigma


def d1_d2(S, K, r, sigma, T, q=0.0):
    """Black-Scholes d1 and d2.

    d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T)), d2 = d1 - sigma sqrt(T).
    q is a continuous dividend yield (Merton), default 0.

    >>> round(float(d1_d2(100, 100, 0.05, 0.2, 1)[0]), 2)
    0.35
    """
    S, K, T, sigma = _check(S, K, T, sigma)
    r = np.asarray(r, dtype=float) - np.asarray(q, dtype=float)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def black_scholes_call(S, K, r, sigma, T, q=0.0):
    """European call price, C = S e^(-qT) N(d1) - K e^(-rT) N(d2).
    q is a continuous dividend yield (Merton), default 0.

    Args: spot S, strike K, rate r, volatility sigma (annual), time T (years).

    >>> round(float(black_scholes_call(100, 100, 0.05, 0.2, 1)), 2)
    10.45
    """
    d1, d2 = d1_d2(S, K, r, sigma, T, q)
    S, K, T, _ = _check(S, K, T, sigma)
    out = S * np.exp(-np.asarray(q, float) * T) * norm.cdf(d1) - K * np.exp(-np.asarray(r) * T) * norm.cdf(d2)
    return float(out) if np.ndim(out) == 0 else out


def black_scholes_put(S, K, r, sigma, T, q=0.0):
    """European put price, P = K exp(-rT) N(-d2) - S e^(-qT) N(-d1) (q = dividend yield, default 0).

    >>> round(float(black_scholes_put(100, 100, 0.05, 0.2, 1)), 2)
    5.57
    """
    d1, d2 = d1_d2(S, K, r, sigma, T, q)
    S, K, T, _ = _check(S, K, T, sigma)
    out = K * np.exp(-np.asarray(r) * T) * norm.cdf(-d2) - S * np.exp(-np.asarray(q, float) * T) * norm.cdf(-d1)
    return float(out) if np.ndim(out) == 0 else out


def put_from_call(call, S, K, r, T, q=0.0):
    """Put price from put-call parity, P = C - S e^(-qT) + K exp(-rT).
    q is a continuous dividend yield (Merton), default 0.

    >>> round(float(put_from_call(10.45, 100, 100, 0.05, 1)), 2)
    5.57
    """
    if np.any(np.asarray(call) < 0):
        raise ValueError("call price cannot be negative")
    out = np.asarray(call, float) - S * np.exp(-np.asarray(q, float) * T) + K * np.exp(-np.asarray(r) * T)
    return float(out) if np.ndim(out) == 0 else out


def call_from_put(put, S, K, r, T, q=0.0):
    """Call price from put-call parity, C = P + S e^(-qT) - K exp(-rT).
    q is a continuous dividend yield (Merton), default 0.

    >>> round(float(call_from_put(5.57, 100, 100, 0.05, 1)), 2)
    10.45
    """
    if np.any(np.asarray(put) < 0):
        raise ValueError("put price cannot be negative")
    out = np.asarray(put, float) + S * np.exp(-np.asarray(q, float) * T) - K * np.exp(-np.asarray(r) * T)
    return float(out) if np.ndim(out) == 0 else out


def parity_gap(call, put, S, K, r, T, q=0.0):
    """Arbitrage gap (C - P) - (S e^(-qT) - K exp(-rT)). Zero means no arbitrage.
    q is a continuous dividend yield (Merton), default 0.

    Positive: calls rich vs puts (sell call, buy put, buy stock, borrow).
    Negative: calls cheap vs puts (buy call, sell put, short stock, lend).

    >>> round(float(parity_gap(10.45, 5.57, 100, 100, 0.05, 1)), 2)
    0.0
    """
    out = (np.asarray(call, float) - np.asarray(put, float)) - (
        S * np.exp(-np.asarray(q, float) * T) - K * np.exp(-np.asarray(r) * T)
    )
    return float(out) if np.ndim(out) == 0 else out


def delta(S, K, r, sigma, T, kind: str = "call", q=0.0):
    """Delta, dV/dS. Call: e^(-qT) N(d1). Put: e^(-qT) (N(d1) - 1).

    >>> round(float(delta(100, 100, 0.05, 0.2, 1)), 2)
    0.64
    """
    d1, _ = d1_d2(S, K, r, sigma, T, q)
    eq = np.exp(-np.asarray(q, float) * np.asarray(T, float))
    if kind == "call":
        out = eq * norm.cdf(d1)
    elif kind == "put":
        out = eq * (norm.cdf(d1) - 1.0)
    else:
        raise ValueError("kind must be 'call' or 'put'")
    return float(out) if np.ndim(out) == 0 else out


def gamma(S, K, r, sigma, T, q=0.0):
    """Gamma, d2V/dS2 = e^(-qT) pdf(d1) / (S sigma sqrt(T)). Same for call and put.

    >>> round(float(gamma(100, 100, 0.05, 0.2, 1)), 4)
    0.0188
    """
    d1, _ = d1_d2(S, K, r, sigma, T, q)
    S, K, T, sigma = _check(S, K, T, sigma)
    out = np.exp(-np.asarray(q, float) * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))
    return float(out) if np.ndim(out) == 0 else out


def vega(S, K, r, sigma, T, q=0.0):
    """Vega, dV/dsigma = S e^(-qT) pdf(d1) sqrt(T), per 1.00 of vol (divide by 100 for 1 vol point).

    >>> round(float(vega(100, 100, 0.05, 0.2, 1)), 2)
    37.52
    """
    d1, _ = d1_d2(S, K, r, sigma, T, q)
    S, K, T, _ = _check(S, K, T, sigma)
    out = S * np.exp(-np.asarray(q, float) * T) * norm.pdf(d1) * np.sqrt(T)
    return float(out) if np.ndim(out) == 0 else out


def theta(S, K, r, sigma, T, kind: str = "call", q=0.0):
    """Theta, dV/dt per year (negative for long options; divide by 365 for per day).

    >>> round(float(theta(100, 100, 0.05, 0.2, 1)), 2)
    -6.41
    """
    d1, d2 = d1_d2(S, K, r, sigma, T, q)
    S, K, T, sigma = _check(S, K, T, sigma)
    r = np.asarray(r, float)
    q = np.asarray(q, float)
    Sq = S * np.exp(-q * T)
    decay = -Sq * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
    if kind == "call":
        out = decay - r * K * np.exp(-r * T) * norm.cdf(d2) + q * Sq * norm.cdf(d1)
    elif kind == "put":
        out = decay + r * K * np.exp(-r * T) * norm.cdf(-d2) - q * Sq * norm.cdf(-d1)
    else:
        raise ValueError("kind must be 'call' or 'put'")
    return float(out) if np.ndim(out) == 0 else out


def rho(S, K, r, sigma, T, kind: str = "call", q=0.0):
    """Rho, dV/dr per 1.00 of rate.

    >>> round(float(rho(100, 100, 0.05, 0.2, 1)), 2)
    53.23
    """
    _, d2 = d1_d2(S, K, r, sigma, T, q)
    S, K, T, _ = _check(S, K, T, sigma)
    disc = K * T * np.exp(-np.asarray(r, float) * T)
    if kind == "call":
        out = disc * norm.cdf(d2)
    elif kind == "put":
        out = -disc * norm.cdf(-d2)
    else:
        raise ValueError("kind must be 'call' or 'put'")
    return float(out) if np.ndim(out) == 0 else out


def implied_vol(price, S, K, r, T, kind: str = "call", lo: float = 1e-6, hi: float = 5.0, q: float = 0.0) -> float:
    """Implied volatility: the sigma with BS(sigma) = market price (Brent root find).

    Raises ValueError if the price is outside no-arbitrage bounds.
    If the root lies above ``hi`` the upper bracket is doubled (up to a vol of
    1000, i.e. 100000%), so very high vols such as 6.0 round-trip.
    ``q`` is the continuous dividend yield (default 0).

    >>> round(implied_vol(10.4506, 100, 100, 0.05, 1), 3)
    0.2
    """
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if S <= 0 or K <= 0 or T <= 0:
        raise ValueError("S, K, T must be positive")
    f = black_scholes_call if kind == "call" else black_scholes_put
    disc = K * math.exp(-r * T)
    Sq = S * math.exp(-q * T)
    lower = max(Sq - disc, 0.0) if kind == "call" else max(disc - Sq, 0.0)
    upper = Sq if kind == "call" else disc
    if not (lower < price < upper):
        raise ValueError("price outside no-arbitrage bounds")
    g = lambda s: f(S, K, r, s, T, q) - price  # noqa: E731
    while g(hi) < 0 and hi < 1000.0:
        hi *= 2.0
    if g(lo) > 0 or g(hi) < 0:
        raise ValueError("no implied vol in [lo, hi]")
    return float(brentq(g, lo, hi, xtol=1e-12))


def gamma_pnl(gamma_, S, realized_vol, implied_vol_, dt):
    """Gamma P&L of a delta-hedged option over dt years.

    P&L ~ 0.5 * Gamma * S^2 * (sigma_realized^2 - sigma_implied^2) * dt.

    >>> round(float(gamma_pnl(0.0188, 100, 0.30, 0.20, 1 / 252)), 4)
    0.0187
    """
    if np.any(np.asarray(realized_vol) < 0) or np.any(np.asarray(implied_vol_) < 0):
        raise ValueError("volatility cannot be negative")
    if np.any(np.asarray(dt) < 0):
        raise ValueError("dt cannot be negative")
    out = 0.5 * np.asarray(gamma_) * np.asarray(S) ** 2 * (
        np.asarray(realized_vol) ** 2 - np.asarray(implied_vol_) ** 2
    ) * np.asarray(dt)
    return float(out) if np.ndim(out) == 0 else out


def breakeven_move(sigma_implied, S, dt):
    """One-day (dt) break-even move for a delta-hedged long gamma position.

    The hedge breaks even when |dS| = S * sigma_implied * sqrt(dt).

    >>> round(float(breakeven_move(0.20, 100, 1 / 252)), 3)
    1.26
    """
    if np.any(np.asarray(sigma_implied) < 0) or np.any(np.asarray(dt) < 0):
        raise ValueError("sigma and dt must be non-negative")
    out = np.asarray(S) * np.asarray(sigma_implied) * np.sqrt(np.asarray(dt))
    return float(out) if np.ndim(out) == 0 else out
