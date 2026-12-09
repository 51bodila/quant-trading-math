"""Level 9: microstructure and execution.

Tagline: where the edge leaks out.

Spread and mid, order-book imbalance, square-root impact, VWAP/TWAP/shortfall
and the Avellaneda-Stoikov market-making quotes. Only numpy is needed.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "mid_price",
    "spread_bps",
    "half_spread_cost_bps",
    "book_imbalance",
    "weighted_mid",
    "sqrt_impact",
    "vwap",
    "twap",
    "implementation_shortfall",
    "reservation_price",
    "optimal_spread",
    "as_quotes",
]


def _arr(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def mid_price(bid, ask):
    """Mid price (bid + ask) / 2.

    >>> float(mid_price(99.98, 100.02))
    100.0
    """
    b, a = _arr(bid, "bid"), _arr(ask, "ask")
    if np.any(b <= 0) or np.any(a <= 0):
        raise ValueError("prices must be positive")
    if np.any(a < b):
        raise ValueError("ask must be >= bid")
    return (b + a) / 2.0


def spread_bps(bid, ask):
    """Quoted spread in basis points of the mid: (ask - bid) / mid * 1e4.

    >>> round(float(spread_bps(99.98, 100.02)), 6)
    4.0
    """
    m = mid_price(bid, ask)
    return (_arr(ask, "ask") - _arr(bid, "bid")) / m * 1e4


def half_spread_cost_bps(bid, ask):
    """Cost of crossing the spread once (half the spread), in bps.

    A round trip (buy at ask, sell at bid) costs the full spread.

    >>> round(float(half_spread_cost_bps(99.98, 100.02)), 6)
    2.0
    """
    return spread_bps(bid, ask) / 2.0


def book_imbalance(bid_size, ask_size):
    """I = Q_bid / (Q_bid + Q_ask), in [0, 1]. Above 0.5 the bid side is heavier.

    >>> float(book_imbalance(10, 30))
    0.25
    """
    qb, qa = _arr(bid_size, "bid_size"), _arr(ask_size, "ask_size")
    if np.any(qb < 0) or np.any(qa < 0):
        raise ValueError("sizes must be >= 0")
    tot = qb + qa
    if np.any(tot == 0):
        raise ValueError("total size must be > 0")
    return qb / tot


def weighted_mid(bid, ask, bid_size, ask_size):
    """Size-weighted mid (P_bid*Q_ask + P_ask*Q_bid) / (Q_bid + Q_ask).

    A thin ask pulls fair value toward the ask, a thin bid toward the bid.

    >>> round(float(weighted_mid(99.98, 100.02, 10, 30)), 6)
    99.99
    """
    b, a = _arr(bid, "bid"), _arr(ask, "ask")
    qb, qa = _arr(bid_size, "bid_size"), _arr(ask_size, "ask_size")
    if np.any(qb < 0) or np.any(qa < 0):
        raise ValueError("sizes must be >= 0")
    tot = qb + qa
    if np.any(tot == 0):
        raise ValueError("total size must be > 0")
    if np.any(a < b):
        raise ValueError("ask must be >= bid")
    return (b * qa + a * qb) / tot


def sqrt_impact(sigma, order_size, daily_volume, y: float = 1.0):
    """Square-root impact: dP/P = Y * sigma * sqrt(Q / V).

    sigma is the daily volatility (0.02 = 2%). Returns a fraction of price.

    >>> round(float(sqrt_impact(0.02, 1, 100)), 6)
    0.002
    """
    s, q, v = _arr(sigma, "sigma"), _arr(order_size, "order_size"), _arr(daily_volume, "daily_volume")
    if np.any(s < 0):
        raise ValueError("sigma must be >= 0")
    if np.any(q < 0):
        raise ValueError("order_size must be >= 0")
    if np.any(v <= 0):
        raise ValueError("daily_volume must be > 0")
    if y < 0:
        raise ValueError("y must be >= 0")
    return y * s * np.sqrt(q / v)


def vwap(prices, quantities) -> float:
    """Volume-weighted average price: sum(p*q) / sum(q).

    >>> vwap([100, 101], [10, 30])
    100.75
    """
    p, q = _arr(prices, "prices"), _arr(quantities, "quantities")
    if p.shape != q.shape or p.ndim != 1 or p.size == 0:
        raise ValueError("prices and quantities must be equal-length non-empty 1-D")
    if np.any(q < 0) or q.sum() <= 0:
        raise ValueError("quantities must be >= 0 with positive sum")
    return float(np.dot(p, q) / q.sum())


def twap(prices) -> float:
    """Time-weighted average price: equal slices over time, so the plain mean.

    >>> twap([100, 101])
    100.5
    """
    p = _arr(prices, "prices")
    if p.ndim != 1 or p.size == 0:
        raise ValueError("prices must be non-empty 1-D")
    return float(p.mean())


def implementation_shortfall(side: str, decision_price: float, fill_prices, fill_quantities,
                             total_quantity: float | None = None, final_price: float | None = None) -> float:
    """Shortfall = paper P&L - real P&L, as a cost in currency (positive = you lost).

    side is "buy" or "sell". Paper trade: the whole order at decision_price.
    Real trade: the fills. Unfilled quantity (if total_quantity is larger than
    the filled amount) is charged against final_price (opportunity cost).

    >>> round(implementation_shortfall("buy", 100, [100.1, 100.3], [50, 50]), 6)
    20.0
    """
    if side not in ("buy", "sell"):
        raise ValueError("side must be 'buy' or 'sell'")
    if decision_price <= 0:
        raise ValueError("decision_price must be positive")
    p, q = _arr(fill_prices, "fill_prices"), _arr(fill_quantities, "fill_quantities")
    if p.shape != q.shape or p.ndim != 1:
        raise ValueError("fills must be equal-length 1-D")
    if np.any(q < 0):
        raise ValueError("quantities must be >= 0")
    sgn = 1.0 if side == "buy" else -1.0
    cost = sgn * float(np.dot(p - decision_price, q))
    filled = float(q.sum())
    if total_quantity is not None:
        if total_quantity < filled:
            raise ValueError("total_quantity < filled quantity")
        if total_quantity > filled:
            if final_price is None:
                raise ValueError("final_price needed for unfilled quantity")
            cost += sgn * (final_price - decision_price) * (total_quantity - filled)
    return float(cost)


def reservation_price(mid, inventory, gamma, sigma, time_left):
    """Avellaneda-Stoikov reservation price r = s - q * gamma * sigma^2 * (T - t).

    Long inventory (q > 0) pushes r below the mid, so you sell more easily.

    >>> round(float(reservation_price(100, 5, 0.1, 2, 1)), 6)
    98.0
    """
    s, q, g, sg, tl = (_arr(x, n) for x, n in
                       ((mid, "mid"), (inventory, "inventory"), (gamma, "gamma"),
                        (sigma, "sigma"), (time_left, "time_left")))
    if np.any(g <= 0):
        raise ValueError("gamma must be > 0")
    if np.any(sg < 0):
        raise ValueError("sigma must be >= 0")
    if np.any(tl < 0):
        raise ValueError("time_left must be >= 0")
    return s - q * g * sg**2 * tl


def optimal_spread(gamma, sigma, time_left, k):
    """Avellaneda-Stoikov total spread = gamma sigma^2 (T - t) + (2/gamma) ln(1 + gamma/k).

    >>> round(float(optimal_spread(0.1, 0.02, 1, 1.5)), 4)
    1.2908
    """
    g, sg, tl, kk = (_arr(x, n) for x, n in
                     ((gamma, "gamma"), (sigma, "sigma"), (time_left, "time_left"), (k, "k")))
    if np.any(g <= 0):
        raise ValueError("gamma must be > 0")
    if np.any(sg < 0):
        raise ValueError("sigma must be >= 0")
    if np.any(tl < 0):
        raise ValueError("time_left must be >= 0")
    if np.any(kk <= 0):
        raise ValueError("k must be > 0")
    return g * sg**2 * tl + (2.0 / g) * np.log1p(g / kk)


def as_quotes(mid, inventory, gamma, sigma, time_left, k):
    """Bid and ask centred on the reservation price: (r - spread/2, r + spread/2).

    >>> b, a = as_quotes(100, 0, 0.1, 0.02, 1, 1.5)
    >>> round(float(a - b), 4)
    1.2908
    """
    r = reservation_price(mid, inventory, gamma, sigma, time_left)
    half = optimal_spread(gamma, sigma, time_left, k) / 2.0
    return r - half, r + half
