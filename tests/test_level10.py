import numpy as np
import pytest

from qtmath.level10_research_ml import (
    classification_metrics, deflated_sharpe_ratio, expected_duration,
    expected_max_sharpe, f1_score, fit_gaussian_hmm, hmm_filter, lag_signal,
    precision, probabilistic_sharpe_ratio, recall, stationary_distribution,
    strategy_returns, survivorship_bias, walk_forward_splits,
)


# ---- 10.1 Backtest biases
def test_lookahead_fakes_edge_and_lag_removes_it():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 5000)
    sig = np.sign(r)  # "signal" that peeks at the same bar's return
    cheat = strategy_returns(sig, r, lag=0)
    honest = strategy_returns(sig, r, lag=1)
    assert cheat.mean() > 0.007           # fake: about 0.8% per bar
    assert abs(honest.mean()) < 0.0007    # no edge once traded at t+1


def test_lag_signal_shifts():
    assert lag_signal([1, -1, 1]).tolist() == [0, 1, -1]
    assert lag_signal([1, 2], lag=5).tolist() == [0, 0]
    assert lag_signal([1, 2], lag=0).tolist() == [1, 2]


def test_missing_costs_leak():
    r = np.full(10, 0.001)
    sig = np.array([1, -1] * 5)
    free = strategy_returns(sig, r, cost=0.0).sum()
    paid = strategy_returns(sig, r, cost=0.002).sum()
    assert paid < free - 0.01


def test_survivorship_bias():
    assert survivorship_bias([0.10, 0.06, -0.50, -0.30], [True, True, False, False]) == pytest.approx(0.24)
    assert survivorship_bias([0.1, 0.1], [True, True]) == 0.0


def test_biases_invalid():
    with pytest.raises(ValueError):
        lag_signal([1, 2], lag=-1)
    with pytest.raises(ValueError):
        strategy_returns([1, 2], [0.1], lag=1)
    with pytest.raises(ValueError):
        strategy_returns([1], [0.1], cost=-1)
    with pytest.raises(ValueError):
        survivorship_bias([0.1, 0.2], [False, False])


# ---- 10.2 Walk-forward
def test_walk_forward_train_before_test():
    splits = list(walk_forward_splits(100, 40, 10))
    assert len(splits) == 6
    for tr, te in splits:
        assert tr.max() < te.min()
        assert len(tr) == 40 and len(te) == 10


def test_walk_forward_every_test_point_once_and_never_in_train_before():
    splits = list(walk_forward_splits(30, 10, 5))
    tests = np.concatenate([te for _, te in splits])
    assert len(tests) == len(set(tests.tolist()))  # unlike shuffled k-fold, no reuse of future in train
    assert tests.min() == 10


def test_walk_forward_purge_and_expanding():
    (tr, te), *_ = walk_forward_splits(20, 10, 5, purge=3)
    assert tr.max() == 6 and te.min() == 10   # gap of 3 samples between them
    sp = list(walk_forward_splits(20, 10, 5, expanding=True))
    assert all(tr[0] == 0 for tr, _ in sp)
    assert len(sp[-1][0]) > len(sp[0][0])


def test_walk_forward_invalid():
    with pytest.raises(ValueError):
        list(walk_forward_splits(10, 0, 2))
    with pytest.raises(ValueError):
        list(walk_forward_splits(10, 5, 2, purge=5))
    assert list(walk_forward_splits(5, 5, 1)) == []


# ---- 10.3 Deflated Sharpe
def test_sheet_sr0_n50():
    assert expected_max_sharpe(50, 0.5) == pytest.approx(1.14, abs=0.005)


def test_interview_100_strategies():
    # Best of 100 tries with sigma 0.5 must beat about 1.27 to be real.
    assert expected_max_sharpe(100, 0.5) == pytest.approx(1.265, abs=0.005)
    assert expected_max_sharpe(100, 0.5) > expected_max_sharpe(50, 0.5)


def test_sr0_edges():
    assert expected_max_sharpe(1, 0.5) == 0.0
    assert expected_max_sharpe(50, 0.0) == 0.0
    with pytest.raises(ValueError):
        expected_max_sharpe(0, 0.5)
    with pytest.raises(ValueError):
        expected_max_sharpe(10, -0.1)


def test_psr_and_dsr():
    assert probabilistic_sharpe_ratio(0.1, 0.0, 100) == pytest.approx(0.8395, abs=1e-3)
    assert probabilistic_sharpe_ratio(0.0, 0.0, 100) == pytest.approx(0.5)
    # more trials -> lower deflated probability
    assert deflated_sharpe_ratio(0.3, 100, 0.1, 250) < deflated_sharpe_ratio(0.3, 2, 0.1, 250)
    with pytest.raises(ValueError):
        probabilistic_sharpe_ratio(0.1, 0.0, 1)


# ---- 10.4 Precision, recall, F1
def test_formulas():
    assert precision(8, 2) == pytest.approx(0.8)
    assert recall(8, 8) == pytest.approx(0.5)
    assert f1_score(8, 2, 8) == pytest.approx(2 * 0.8 * 0.5 / 1.3)


def test_accuracy_99_but_useless():
    y = np.zeros(1000, dtype=int)
    y[:10] = 1                       # 1% real winners
    m = classification_metrics(y, np.zeros(1000, dtype=int))
    assert m["accuracy"] == pytest.approx(0.99)
    assert m["recall"] == 0.0 and m["f1"] == 0.0


def test_metrics_edges():
    assert precision(0, 0) == 0.0
    assert recall(0, 0) == 0.0
    assert f1_score(0, 5, 5) == 0.0
    with pytest.raises(ValueError):
        precision(-1, 2)
    with pytest.raises(ValueError):
        classification_metrics([1, 0], [1])


# ---- 10.5 Regime models
P2 = [[0.9, 0.1], [0.2, 0.8]]


def test_stationary_and_duration():
    assert stationary_distribution(P2) == pytest.approx([2 / 3, 1 / 3])
    assert expected_duration(P2) == pytest.approx([10, 5])
    assert expected_duration([[1.0, 0.0], [0.5, 0.5]])[0] == np.inf


def test_filter_has_no_lookahead():
    rng = np.random.default_rng(3)
    x = np.r_[rng.normal(0.01, 0.01, 50), rng.normal(-0.04, 0.03, 50)]
    args = ([[0.95, 0.05], [0.05, 0.95]], [0.01, -0.04], [0.01, 0.03])
    full = hmm_filter(x, *args)
    part = hmm_filter(x[:60], *args)
    np.testing.assert_allclose(full[:60], part)       # future data never changes past labels
    assert full.sum(axis=1) == pytest.approx(np.ones(100))
    assert full[-1, 1] > 0.9 and full[10, 0] > 0.9


def test_fit_recovers_regimes():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0.001, 0.005, 400), rng.normal(-0.002, 0.03, 400),
              rng.normal(0.001, 0.005, 400)]
    P, mu, sd, ll = fit_gaussian_hmm(x, 2)
    assert P.shape == (2, 2) and P.sum(axis=1) == pytest.approx([1, 1])
    assert sd.max() > 3 * sd.min()
    assert np.isfinite(ll)
    assert np.diag(P).min() > 0.9  # regimes are sticky


def test_hmm_invalid():
    with pytest.raises(ValueError):
        stationary_distribution([[0.5, 0.6], [0.5, 0.5]])
    with pytest.raises(ValueError):
        hmm_filter([0.1], P2, [0, 0], [0.0, 1.0])
    with pytest.raises(ValueError):
        fit_gaussian_hmm([0.1] * 5)
