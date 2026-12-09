import numpy as np
import pytest

from qtmath.level08_portfolio_risk import (
    alpha, annualize_sharpe, beta, capm_expected_return,
    fama_french_expected_excess, kelly_bet_fraction, kelly_continuous,
    max_drawdown, ols_factor_loadings, parametric_es, parametric_var,
    sharpe_ratio,
)


# 8.1 CAPM
def test_beta_identity():
    m = np.array([0.01, -0.02, 0.03, 0.00, 0.015])
    assert beta(2 * m + 0.001, m) == pytest.approx(2.0)


def test_beta_market_is_one():
    m = [0.01, -0.02, 0.03]
    assert beta(m, m) == pytest.approx(1.0)


def test_capm_and_alpha():
    assert capm_expected_return(1.0, 0.03, 0.08) == pytest.approx(0.08)
    assert capm_expected_return(0.0, 0.03, 0.08) == pytest.approx(0.03)
    assert alpha(0.12, 1.5, 0.03, 0.08) == pytest.approx(0.015)


def test_beta_errors():
    with pytest.raises(ValueError):
        beta([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        beta([1, 2, 3], [1, 1, 1])


# 8.2 Fama-French
def test_ff_recovers_loadings():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(200, 3))
    y = 0.001 + f @ np.array([1.1, 0.4, -0.3])
    c = ols_factor_loadings(y, f)
    assert c == pytest.approx([0.001, 1.1, 0.4, -0.3], abs=1e-9)


def test_ff_expected_excess():
    assert fama_french_expected_excess(0, 1, 0.5, 0.3, 0.06, 0.02, 0.03) == pytest.approx(0.079)


def test_ff_errors():
    with pytest.raises(ValueError):
        ols_factor_loadings([1, 2], [[1, 2, 3], [4, 5, 6]])


# 8.3 Sharpe
def test_sharpe_daily_to_annual():
    assert annualize_sharpe(0.1) == pytest.approx(1.59, abs=0.005)


def test_sharpe_ratio_value_and_errors():
    assert sharpe_ratio([0.02, 0.0, 0.01, 0.03]) == pytest.approx(1.1619, abs=1e-4)
    with pytest.raises(ValueError):
        sharpe_ratio([0.01, 0.01, 0.01])
    with pytest.raises(ValueError):
        annualize_sharpe(0.1, 0)


# 8.4 Kelly
def test_kelly_even_odds():
    assert kelly_bet_fraction(0.55, 1.0) == pytest.approx(0.10)
    assert kelly_bet_fraction(0.55, 1.0) / 2 == pytest.approx(0.05)  # half Kelly


def test_kelly_no_edge_and_errors():
    assert kelly_bet_fraction(0.5, 1.0) == pytest.approx(0.0)
    assert kelly_bet_fraction(0.4, 1.0) < 0
    with pytest.raises(ValueError):
        kelly_bet_fraction(1.2)
    with pytest.raises(ValueError):
        kelly_bet_fraction(0.5, 0)


def test_kelly_continuous():
    assert kelly_continuous(0.10, 0.02, 0.20) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        kelly_continuous(0.1, 0.0, 0.0)


# 8.5 VaR, ES, drawdown
def test_var_sheet_number():
    assert parametric_var(0.02, 1_000_000) == pytest.approx(32_900, rel=1e-3)


def test_es_sheet_number():
    assert parametric_es(0.02, 1_000_000) == pytest.approx(41_300, rel=2e-3)


def test_es_exceeds_var_and_errors():
    assert parametric_es(0.02, 1e6) > parametric_var(0.02, 1e6)
    with pytest.raises(ValueError):
        parametric_var(-0.01, 1e6)
    with pytest.raises(ValueError):
        parametric_es(0.02, 1e6, 1.0)


def test_max_drawdown():
    assert max_drawdown([100, 120, 90, 110, 80, 130]) == pytest.approx(1 / 3)
    assert max_drawdown([1, 2, 3]) == 0.0
    with pytest.raises(ValueError):
        max_drawdown([])
