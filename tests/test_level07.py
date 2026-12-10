import math

import numpy as np
import pytest

from qtmath.level07_derivatives import (
    black_scholes_call, black_scholes_put, breakeven_move, call_from_put, d1_d2,
    delta, gamma, gamma_pnl, implied_vol, parity_gap, put_from_call, rho, theta, vega,
)

ARGS = dict(S=100, K=100, r=0.05, sigma=0.2, T=1)


# 7.1 Black-Scholes
def test_bs_call_sheet():
    assert black_scholes_call(100, 100, 0.05, 0.2, 1) == pytest.approx(10.45, abs=0.005)


def test_d1_d2():
    d1, d2 = d1_d2(100, 100, 0.05, 0.2, 1)
    assert d1 == pytest.approx(0.35) and d2 == pytest.approx(0.15)


def test_bs_vectorised_and_deep_itm():
    out = black_scholes_call(np.array([90, 100, 110]), 100, 0.05, 0.2, 1)
    assert out.shape == (3,) and np.all(np.diff(out) > 0)
    assert black_scholes_call(1000, 100, 0.05, 0.2, 1) == pytest.approx(1000 - 100 * math.exp(-0.05), abs=1e-6)


@pytest.mark.parametrize("bad", [dict(sigma=-0.1), dict(sigma=0), dict(T=0), dict(S=-1), dict(K=0)])
def test_bs_invalid(bad):
    a = {**ARGS, **bad}
    with pytest.raises(ValueError):
        black_scholes_call(a["S"], a["K"], a["r"], a["sigma"], a["T"])


# 7.2 Put-call parity
def test_put_sheet():
    assert put_from_call(10.45, 100, 100, 0.05, 1) == pytest.approx(5.57, abs=0.005)
    assert black_scholes_put(100, 100, 0.05, 0.2, 1) == pytest.approx(5.57, abs=0.005)


def test_parity_holds_for_bs_any_inputs():
    c = black_scholes_call(87, 95, 0.03, 0.35, 0.4)
    p = black_scholes_put(87, 95, 0.03, 0.35, 0.4)
    assert parity_gap(c, p, 87, 95, 0.03, 0.4) == pytest.approx(0, abs=1e-10)
    assert call_from_put(p, 87, 95, 0.03, 0.4) == pytest.approx(c)


def test_parity_arbitrage_detected():
    assert parity_gap(12.0, 5.57, 100, 100, 0.05, 1) > 1.0  # call too rich
    with pytest.raises(ValueError):
        put_from_call(-1, 100, 100, 0.05, 1)


# 7.3 Greeks
def test_delta_sheet():
    assert delta(100, 100, 0.05, 0.2, 1) == pytest.approx(0.64, abs=0.005)
    assert delta(100, 100, 0.05, 0.2, 1, "put") == pytest.approx(0.64 - 1, abs=0.005)


def test_greeks_match_finite_differences():
    h = 1e-3
    f = lambda S=100, s=0.2, T=1: black_scholes_call(S, 100, 0.05, s, T)  # noqa: E731
    assert delta(100, 100, 0.05, 0.2, 1) == pytest.approx((f(S=100 + h) - f(S=100 - h)) / (2 * h), rel=1e-5)
    assert gamma(100, 100, 0.05, 0.2, 1) == pytest.approx((f(S=100 + h) - 2 * f() + f(S=100 - h)) / h**2, rel=1e-3)
    assert vega(100, 100, 0.05, 0.2, 1) == pytest.approx((f(s=0.2 + h) - f(s=0.2 - h)) / (2 * h), rel=1e-5)
    assert theta(100, 100, 0.05, 0.2, 1) == pytest.approx(-(f(T=1 + h) - f(T=1 - h)) / (2 * h), rel=1e-5)
    g = lambda r: black_scholes_call(100, 100, r, 0.2, 1)  # noqa: E731
    assert rho(100, 100, 0.05, 0.2, 1) == pytest.approx((g(0.05 + h) - g(0.05 - h)) / (2 * h), rel=1e-5)


def test_gamma_highest_at_the_money_near_expiry():
    T = 1 / 52
    atm = gamma(100, 100, 0.0, 0.2, T)
    assert atm > gamma(90, 100, 0.0, 0.2, T) and atm > gamma(110, 100, 0.0, 0.2, T)
    assert atm > gamma(100, 100, 0.0, 0.2, 1.0)  # shorter expiry, bigger gamma


def test_greeks_invalid_kind():
    with pytest.raises(ValueError):
        delta(100, 100, 0.05, 0.2, 1, "swap")
    with pytest.raises(ValueError):
        theta(100, 100, 0.05, 0.2, 1, "x")
    with pytest.raises(ValueError):
        rho(100, 100, 0.05, 0.2, 1, "x")


# 7.4 Implied vol
def test_implied_vol_sheet_roundtrip():
    # sheet: call = 10.45 at sigma = 20% (rounded price gives ~20%)
    assert implied_vol(10.45, 100, 100, 0.05, 1) == pytest.approx(0.2, abs=1e-3)


@pytest.mark.parametrize("sig", [0.05, 0.2, 0.8, 2.0])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_implied_vol_roundtrip(sig, kind):
    f = black_scholes_call if kind == "call" else black_scholes_put
    p = f(100, 110, 0.03, sig, 0.5)
    assert implied_vol(p, 100, 110, 0.03, 0.5, kind) == pytest.approx(sig, abs=1e-6)


def test_implied_vol_arbitrage_price_rejected():
    with pytest.raises(ValueError):
        implied_vol(0.5, 100, 100, 0.05, 1)  # below intrinsic bound for ATM call? lower=4.88
    with pytest.raises(ValueError):
        implied_vol(101, 100, 100, 0.05, 1)  # above spot


# 7.5 Gamma P&L
def test_gamma_pnl_sign_and_value():
    g = gamma(100, 100, 0.05, 0.2, 1)
    win = gamma_pnl(g, 100, 0.30, 0.20, 1 / 252)
    assert win == pytest.approx(0.5 * g * 100**2 * (0.09 - 0.04) / 252)
    assert win > 0 > gamma_pnl(g, 100, 0.10, 0.20, 1 / 252)


def test_gamma_pnl_flat_market_is_theta_bleed():
    # realized vol 0: P&L = -0.5 * Gamma S^2 sigma_i^2 dt, which is the theta paid
    g = gamma(100, 100, 0.0, 0.2, 1)
    assert gamma_pnl(g, 100, 0.0, 0.2, 1 / 252) < 0
    assert gamma_pnl(g, 100, 0.2, 0.2, 1 / 252) == 0


def test_breakeven_move_and_invalid():
    assert breakeven_move(0.2, 100, 1 / 252) == pytest.approx(1.26, abs=0.005)
    with pytest.raises(ValueError):
        gamma_pnl(0.02, 100, -0.1, 0.2, 0.01)
    with pytest.raises(ValueError):
        breakeven_move(-0.2, 100, 0.01)


def test_implied_vol_above_500_percent_roundtrips():
    p = black_scholes_call(100, 150, 0.0, 6.0, 0.02)
    assert implied_vol(p, 100, 150, 0.0, 0.02) == pytest.approx(6.0, abs=1e-6)
    pp = black_scholes_put(100, 60, 0.0, 8.0, 0.02)
    assert implied_vol(pp, 100, 60, 0.0, 0.02, kind="put") == pytest.approx(8.0, abs=1e-6)


def test_dividend_yield_q_zero_matches_old_and_known_value():
    assert black_scholes_call(100, 100, 0.05, 0.2, 1, q=0.0) == black_scholes_call(100, 100, 0.05, 0.2, 1)
    assert delta(100, 100, 0.05, 0.2, 1, q=0.0) == delta(100, 100, 0.05, 0.2, 1)
    assert black_scholes_call(100, 100, 0.05, 0.2, 1, q=0.03) == pytest.approx(8.6525, abs=1e-3)
    assert black_scholes_put(100, 100, 0.05, 0.2, 1, q=0.03) == pytest.approx(6.7309, abs=1e-3)


def test_dividend_yield_parity_greeks_and_iv():
    q, r, T = 0.03, 0.05, 1.0
    c = black_scholes_call(100, 100, r, 0.2, T, q=q)
    p = black_scholes_put(100, 100, r, 0.2, T, q=q)
    assert c - p == pytest.approx(100 * math.exp(-q * T) - 100 * math.exp(-r * T))
    h = 1e-4
    up = black_scholes_call(100 + h, 100, r, 0.2, T, q=q)
    dn = black_scholes_call(100 - h, 100, r, 0.2, T, q=q)
    assert delta(100, 100, r, 0.2, T, q=q) == pytest.approx((up - dn) / (2 * h), rel=1e-5)
    assert gamma(100, 100, r, 0.2, T, q=q) == pytest.approx((up - 2 * c + dn) / h**2, rel=1e-3)
    v = (black_scholes_call(100, 100, r, 0.2 + 1e-5, T, q=q) - black_scholes_call(100, 100, r, 0.2 - 1e-5, T, q=q)) / 2e-5
    assert vega(100, 100, r, 0.2, T, q=q) == pytest.approx(v, rel=1e-5)
    dt = 1e-5
    th = (black_scholes_call(100, 100, r, 0.2, T - dt, q=q) - black_scholes_call(100, 100, r, 0.2, T + dt, q=q)) / (2 * dt)
    assert theta(100, 100, r, 0.2, T, q=q) == pytest.approx(th, rel=1e-4)
    assert implied_vol(c, 100, 100, r, T, q=q) == pytest.approx(0.2, abs=1e-8)
    assert implied_vol(p, 100, 100, r, T, kind="put", q=q) == pytest.approx(0.2, abs=1e-8)
