import numpy as np
import pytest

from qtmath.level03_linear_algebra import (
    condition_number,
    constant_correlation_target,
    covariance_from_vols_corr,
    covariance_matrix,
    eigen_decomposition,
    is_positive_semidefinite,
    ledoit_wolf_covariance,
    ledoit_wolf_intensity,
    min_variance_weights,
    pca_components,
    pca_explained_variance,
    portfolio_variance,
    portfolio_volatility,
    scaled_identity_target,
    shrink_covariance,
    two_asset_volatility,
)


# ---- 3.1 Covariance matrix
def test_covariance_matches_numpy():
    r = np.random.default_rng(1).normal(size=(200, 4))
    assert np.allclose(covariance_matrix(r), np.cov(r, rowvar=False))


def test_covariance_always_psd():
    # Interview: Sigma must be PSD because w' Sigma w is a variance (>= 0).
    r = np.random.default_rng(2).normal(size=(50, 6))
    s = covariance_matrix(r)
    assert is_positive_semidefinite(s)
    for w in np.random.default_rng(3).normal(size=(100, 6)):
        assert w @ s @ w >= -1e-12


def test_non_psd_detected():
    assert not is_positive_semidefinite([[1, 2], [2, 1]])
    with pytest.raises(ValueError):
        portfolio_variance([1, -1], [[1, 2], [2, 1]])


def test_covariance_from_vols_corr():
    s = covariance_from_vols_corr([0.2, 0.2], [[1, 0.5], [0.5, 1]])
    assert np.allclose(s, [[0.04, 0.02], [0.02, 0.04]])
    with pytest.raises(ValueError):
        covariance_from_vols_corr([-0.1, 0.2], np.eye(2))
    with pytest.raises(ValueError):
        covariance_from_vols_corr([0.1, 0.2], [[1, 1.5], [1.5, 1]])


def test_covariance_invalid():
    with pytest.raises(ValueError):
        covariance_matrix([1, 2, 3])
    with pytest.raises(ValueError):
        covariance_matrix([[1, 2]])


# ---- 3.2 Portfolio variance
def test_two_assets_vol_17_3_percent():
    s = covariance_from_vols_corr([0.2, 0.2], [[1, 0.5], [0.5, 1]])
    assert portfolio_variance([0.5, 0.5], s) == pytest.approx(0.03)
    assert portfolio_volatility([0.5, 0.5], s) == pytest.approx(0.1732, abs=5e-5)
    assert two_asset_volatility(0.5, 0.2, 0.2, 0.5) == pytest.approx(0.173205, abs=1e-6)


def test_adding_asset_lowers_risk_when_rho_below_one():
    # Interview: diversification works when rho < 1.
    assert two_asset_volatility(0.5, 0.2, 0.2, 0.99) < 0.2
    assert two_asset_volatility(0.5, 0.2, 0.2, 1.0) == pytest.approx(0.2)
    assert two_asset_volatility(0.5, 0.2, 0.2, -1.0) == pytest.approx(0.0, abs=1e-12)


def test_portfolio_edge_cases():
    with pytest.raises(ValueError):
        portfolio_variance([0.5, 0.5, 0.0], np.eye(2))
    with pytest.raises(ValueError):
        two_asset_volatility(0.5, -0.2, 0.2, 0.5)
    with pytest.raises(ValueError):
        two_asset_volatility(0.5, 0.2, 0.2, 1.5)


# ---- 3.3 Eigenvalues and PCA
def test_eigen_reconstructs_sigma():
    s = covariance_matrix(np.random.default_rng(4).normal(size=(100, 5)))
    lam, q = eigen_decomposition(s)
    assert np.allclose(q @ np.diag(lam) @ q.T, s)
    assert np.all(np.diff(lam) <= 1e-12)


def test_first_component_is_market():
    # 10 stocks, all pairwise correlation 0.5: lambda_1 = 1 + 9 * 0.5 = 5.5, share 55%.
    n = 10
    corr = np.full((n, n), 0.5) + 0.5 * np.eye(n)
    shares, load = pca_components(corr, 2)
    assert shares[0] == pytest.approx(0.55)
    # Everyone loads on it with the same sign and size: it is "the market".
    assert np.all(load[:, 0] > 0)
    assert np.allclose(load[:, 0], load[0, 0])
    assert pca_explained_variance(corr).sum() == pytest.approx(1.0)


def test_pca_edge_cases():
    with pytest.raises(ValueError):
        pca_components(np.eye(3), 4)
    with pytest.raises(ValueError):
        eigen_decomposition([[1, 2], [0, 1]])
    with pytest.raises(ValueError):
        pca_explained_variance(np.zeros((2, 2)))


# ---- 3.4 Inverse and conditioning
def test_condition_number_values():
    assert condition_number([[1, 0.99], [0.99, 1]]) == pytest.approx(199.0)
    assert condition_number(np.eye(5)) == pytest.approx(1.0)
    assert condition_number([[1, 1], [1, 1]]) == float("inf")


def test_500_assets_is_unstable():
    # Interview: 500 assets, 250 days -> Sigma has rank <= 249, so it cannot be inverted.
    r = np.random.default_rng(5).normal(size=(250, 500))
    s = covariance_matrix(r)
    assert np.linalg.matrix_rank(s) <= 249
    assert condition_number(s) == float("inf")
    with pytest.raises(ValueError):
        min_variance_weights(s)


def test_raw_weights_explode_when_ill_conditioned():
    good = np.array([[0.04, 0.0], [0.0, 0.04]])
    assert np.allclose(min_variance_weights(good), [0.5, 0.5])
    # Two almost identical assets with slightly different vols: weights blow up.
    bad = np.array([[0.04, 0.0419], [0.0419, 0.0441]])
    w = min_variance_weights(bad)
    assert w.sum() == pytest.approx(1.0)
    assert np.abs(w).max() > 5.0  # about +730% and -630%
    assert condition_number(bad) > 100 * condition_number(good)


# ---- 3.5 Shrinkage
def test_shrink_endpoints_and_mix():
    s = np.array([[1.0, 0.8], [0.8, 1.0]])
    f = np.eye(2)
    assert np.allclose(shrink_covariance(s, f, 0.0), s)
    assert np.allclose(shrink_covariance(s, f, 1.0), f)
    assert np.allclose(shrink_covariance(s, f, 0.5), [[1, 0.4], [0.4, 1]])
    with pytest.raises(ValueError):
        shrink_covariance(s, f, 1.5)
    with pytest.raises(ValueError):
        shrink_covariance(s, np.eye(3), 0.5)


def test_shrinkage_fixes_conditioning():
    # Bias-variance: S is unbiased but noisy; F is biased but stable. The blend is invertible.
    r = np.random.default_rng(6).normal(size=(60, 40))
    s = covariance_matrix(r)
    f = scaled_identity_target(s)
    mixed = shrink_covariance(s, f, 0.3)
    assert condition_number(mixed) < condition_number(s)
    assert np.isfinite(condition_number(mixed))
    # Better out of sample: true Sigma is identity, shrunk error is smaller.
    assert np.linalg.norm(mixed - np.eye(40)) < np.linalg.norm(s - np.eye(40))


def test_ledoit_wolf():
    r = np.random.default_rng(7).normal(size=(60, 40))
    d = ledoit_wolf_intensity(r)
    assert 0.0 < d < 1.0
    sig, d2 = ledoit_wolf_covariance(r)
    assert d2 == pytest.approx(d)
    assert np.isfinite(condition_number(sig))
    # More data per asset -> less shrinkage.
    big = np.random.default_rng(8).normal(size=(5000, 5))
    assert ledoit_wolf_intensity(big) < d
    with pytest.raises(ValueError):
        ledoit_wolf_intensity([[1.0, 2.0]])


def test_targets():
    s = np.array([[1.0, 0.2], [0.2, 4.0]])
    assert np.allclose(scaled_identity_target(s), 2.5 * np.eye(2))
    f = constant_correlation_target(np.array([[1.0, 0.2], [0.2, 1.0]]))
    assert np.allclose(f, [[1, 0.2], [0.2, 1]])
    with pytest.raises(ValueError):
        constant_correlation_target([[0.0, 0.0], [0.0, 1.0]])
