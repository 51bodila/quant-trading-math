import numpy as np
import pytest

from qtmath.level09_microstructure import (
    as_quotes, book_imbalance, half_spread_cost_bps, implementation_shortfall,
    mid_price, optimal_spread, reservation_price, spread_bps, sqrt_impact,
    twap, vwap, weighted_mid,
)


# 9.1 Spread and mid
def test_mid_and_spread_sheet_book():
    assert mid_price(99.98, 100.02) == pytest.approx(100.0)
    assert spread_bps(99.98, 100.02) == pytest.approx(4.0)


def test_round_trip_pays_full_spread():
    # Buy at ask, sell at bid: lose the spread, i.e. 2 half-spreads.
    assert 2 * half_spread_cost_bps(99.98, 100.02) == pytest.approx(spread_bps(99.98, 100.02))
    assert (100.02 - 99.98) / 100.0 * 1e4 == pytest.approx(4.0)


def test_spread_edge_cases():
    assert spread_bps(100, 100) == 0
    with pytest.raises(ValueError):
        mid_price(100.1, 100.0)
    with pytest.raises(ValueError):
        mid_price(-1, 2)
    assert np.allclose(spread_bps([99.98, 49.99], [100.02, 50.01]), [4.0, 4.0])


# 9.2 Order-book imbalance
def test_interview_bid_10_ask_30():
    assert book_imbalance(10, 30) == pytest.approx(0.25)
    assert weighted_mid(99.98, 100.02, 10, 30) == pytest.approx(99.99)


def test_imbalance_edges():
    assert book_imbalance(5, 5) == 0.5
    assert book_imbalance(0, 7) == 0.0
    with pytest.raises(ValueError):
        book_imbalance(0, 0)
    with pytest.raises(ValueError):
        book_imbalance(-1, 3)


def test_weighted_mid_equal_sizes_is_mid():
    assert weighted_mid(99.98, 100.02, 20, 20) == pytest.approx(100.0)
    # heavy bid pulls fair value up toward the ask
    assert weighted_mid(99.98, 100.02, 30, 10) == pytest.approx(100.01)
    with pytest.raises(ValueError):
        weighted_mid(100.1, 100.0, 1, 1)


# 9.3 Square-root impact
def test_sqrt_impact_sheet_number():
    assert sqrt_impact(0.02, 1, 100, y=1.0) == pytest.approx(0.002)


def test_sqrt_impact_less_than_proportional():
    one = sqrt_impact(0.02, 1, 100)
    four = sqrt_impact(0.02, 4, 100)
    assert four == pytest.approx(2 * one)  # 4x the size, only 2x the impact


def test_sqrt_impact_splitting_helps():
    # Interview: split 1% of volume into 4 equal daily children of 0.25%.
    whole = sqrt_impact(0.02, 1, 100)
    child = sqrt_impact(0.02, 0.25, 100)
    assert child == pytest.approx(whole / 2)


def test_sqrt_impact_validation():
    with pytest.raises(ValueError):
        sqrt_impact(-0.02, 1, 100)
    with pytest.raises(ValueError):
        sqrt_impact(0.02, 1, 0)
    with pytest.raises(ValueError):
        sqrt_impact(0.02, -1, 100)
    assert sqrt_impact(0.02, 0, 100) == 0


# 9.4 VWAP, TWAP, shortfall
def test_vwap_formula_and_twap():
    assert vwap([100, 101], [10, 30]) == pytest.approx(100.75)
    assert twap([100, 101]) == pytest.approx(100.5)


def test_twap_equals_vwap_with_equal_volume():
    p = [10, 11, 12, 13]
    assert vwap(p, [5, 5, 5, 5]) == pytest.approx(twap(p))


def test_vwap_twap_validation():
    with pytest.raises(ValueError):
        vwap([1, 2], [1])
    with pytest.raises(ValueError):
        vwap([1, 2], [0, 0])
    with pytest.raises(ValueError):
        twap([])


def test_shortfall_buy():
    # Paper: 100 shares at 100. Real: 50 at 100.1, 50 at 100.3 -> cost 20.
    assert implementation_shortfall("buy", 100, [100.1, 100.3], [50, 50]) == pytest.approx(20.0)


def test_shortfall_sell_and_unfilled():
    assert implementation_shortfall("sell", 100, [99.9], [100]) == pytest.approx(10.0)
    # 60 of 100 filled at 100, rest missed while price ran to 101 -> 40 lost
    assert implementation_shortfall("buy", 100, [100.0], [60], 100, 101.0) == pytest.approx(40.0)


def test_shortfall_validation():
    with pytest.raises(ValueError):
        implementation_shortfall("hold", 100, [100], [1])
    with pytest.raises(ValueError):
        implementation_shortfall("buy", 100, [100], [1], 5)  # needs final price


# 9.5 Avellaneda-Stoikov
def test_reservation_price_skews_down_when_long():
    # q=5, gamma=0.1, sigma=2, T-t=1: skew = 5*0.1*4*1 = 2
    assert reservation_price(100, 5, 0.1, 2, 1) == pytest.approx(98.0)
    assert reservation_price(100, -5, 0.1, 2, 1) == pytest.approx(102.0)
    assert reservation_price(100, 0, 0.1, 2, 1) == pytest.approx(100.0)


def test_optimal_spread_formula():
    g, s, tl, k = 0.1, 0.02, 1.0, 1.5
    expected = g * s**2 * tl + (2 / g) * np.log(1 + g / k)
    assert optimal_spread(g, s, tl, k) == pytest.approx(expected)
    assert optimal_spread(g, s, tl, k) == pytest.approx(1.2908, abs=1e-4)


def test_interview_long_inventory_moves_quotes_down():
    bid0, ask0 = as_quotes(100, 0, 0.1, 2, 1, 1.5)
    bid1, ask1 = as_quotes(100, 5, 0.1, 2, 1, 1.5)
    assert bid1 < bid0 and ask1 < ask0
    assert (ask1 - bid1) == pytest.approx(ask0 - bid0)
    assert bid0 + ask0 == pytest.approx(200.0)


def test_as_validation():
    with pytest.raises(ValueError):
        reservation_price(100, 1, 0, 1, 1)
    with pytest.raises(ValueError):
        optimal_spread(0.1, -1, 1, 1)
    with pytest.raises(ValueError):
        optimal_spread(0.1, 1, 1, 0)
    with pytest.raises(ValueError):
        reservation_price(100, 1, 0.1, 1, -1)
