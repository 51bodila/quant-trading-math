"""Level 10 · Research and machine learning.

Tagline: the art of not fooling yourself.

Five ideas, as small pure functions on numpy and scipy:

10.1 Backtest biases      lag_signal, strategy_returns, survivorship_bias
10.2 Walk-forward         walk_forward_splits
10.3 Deflated Sharpe      expected_max_sharpe, probabilistic_sharpe_ratio,
                          deflated_sharpe_ratio
10.4 Precision/recall/F1  precision, recall, f1_score, classification_metrics
10.5 Regime models (HMM)  stationary_distribution, expected_duration,
                          hmm_filter, fit_gaussian_hmm
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
from scipy import stats

__all__ = [
    "lag_signal",
    "strategy_returns",
    "survivorship_bias",
    "walk_forward_splits",
    "expected_max_sharpe",
    "probabilistic_sharpe_ratio",
    "deflated_sharpe_ratio",
    "precision",
    "recall",
    "f1_score",
    "classification_metrics",
    "stationary_distribution",
    "expected_duration",
    "hmm_filter",
    "fit_gaussian_hmm",
    "EULER_GAMMA",
]

EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------- 10.1
def lag_signal(signal, lag: int = 1) -> np.ndarray:
    """Shift a signal forward in time so it is traded only after it is known.

    Signal at t becomes the position at t + lag. The first ``lag`` positions are 0.

    >>> lag_signal([1, -1, 1]).tolist()
    [0.0, 1.0, -1.0]
    """
    if int(lag) != lag or lag < 0:
        raise ValueError("lag must be a non-negative integer")
    s = np.asarray(signal, dtype=float)
    if s.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    lag = int(lag)
    out = np.zeros_like(s)
    if lag == 0:
        return s.copy()
    if lag < s.size:
        out[lag:] = s[:-lag]
    return out


def strategy_returns(signal, asset_returns, cost: float = 0.0, lag: int = 1) -> np.ndarray:
    """Per-period strategy return: position * asset return - cost * |trade|.

    ``signal`` is traded ``lag`` bars later (default 1: signal at t, trade at t+1).
    ``lag=0`` is look-ahead and is only useful to show how fake it looks.
    ``cost`` is the proportional cost per unit traded (0.001 = 10 bps).

    >>> strategy_returns([1, 1, 0], [0.01, 0.02, -0.01], cost=0.001).round(4).tolist()
    [0.0, 0.019, -0.01]
    """
    if cost < 0:
        raise ValueError("cost must be non-negative")
    r = np.asarray(asset_returns, dtype=float)
    s = np.asarray(signal, dtype=float)
    if r.shape != s.shape or r.ndim != 1:
        raise ValueError("signal and asset_returns must be 1-D and the same length")
    pos = lag_signal(s, lag)
    trades = np.abs(np.diff(pos, prepend=0.0))
    return pos * r - cost * trades


def survivorship_bias(returns, survived) -> float:
    """Average return of survivors minus the average of everything that was ever listed.

    ``returns`` holds one return per asset, ``survived`` a boolean flag per asset.
    A positive number is the fake edge you get by testing only today's survivors.

    >>> survivorship_bias([0.10, 0.06, -0.50, -0.30], [True, True, False, False])
    0.24
    """
    r = np.asarray(returns, dtype=float)
    m = np.asarray(survived, dtype=bool)
    if r.shape != m.shape or r.ndim != 1 or r.size == 0:
        raise ValueError("returns and survived must be non-empty 1-D arrays of equal length")
    if not m.any():
        raise ValueError("at least one asset must have survived")
    return float(round(r[m].mean() - r.mean(), 12))


# ---------------------------------------------------------------- 10.2
def walk_forward_splits(
    n: int,
    train_size: int,
    test_size: int,
    purge: int = 0,
    expanding: bool = False,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) pairs that roll forward through time.

    Train is always strictly before test. ``purge`` removes the last ``purge``
    samples of the train block, so labels that look ahead into the test block
    do not leak. ``expanding=True`` keeps the train start fixed at 0.

    >>> [(tr.tolist(), te.tolist()) for tr, te in walk_forward_splits(6, 3, 1)]
    [([0, 1, 2], [3]), ([1, 2, 3], [4]), ([2, 3, 4], [5])]
    """
    for name, v in (("n", n), ("train_size", train_size), ("test_size", test_size)):
        if int(v) != v or v <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if purge < 0 or int(purge) != purge:
        raise ValueError("purge must be a non-negative integer")
    if purge >= train_size:
        raise ValueError("purge must be smaller than train_size")
    start = 0
    while start + train_size + test_size <= n:
        tr_end = start + train_size
        tr_start = 0 if expanding else start
        train = np.arange(tr_start, tr_end - int(purge))
        test = np.arange(tr_end, tr_end + test_size)
        yield train, test
        start += test_size


# ---------------------------------------------------------------- 10.3
def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """SR0: the Sharpe the luckiest of N worthless tries is expected to show.

    SR0 = sr_std * [(1-g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e))], g = Euler gamma.

    >>> round(expected_max_sharpe(50, 0.5), 2)
    1.14
    """
    if int(n_trials) != n_trials or n_trials < 1:
        raise ValueError("n_trials must be an integer >= 1")
    if sr_std < 0:
        raise ValueError("sr_std must be non-negative")
    if n_trials == 1:
        return 0.0
    g = EULER_GAMMA
    a = stats.norm.ppf(1.0 - 1.0 / n_trials)
    b = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(sr_std * ((1.0 - g) * a + g * b))


def probabilistic_sharpe_ratio(sr: float, sr_benchmark: float, n_obs: int,
                               skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """Probability that the true Sharpe is above ``sr_benchmark`` (per-period Sharpe).

    ``kurtosis`` is the raw kurtosis (3 for a normal distribution).

    >>> round(probabilistic_sharpe_ratio(0.1, 0.0, 100), 2)
    0.84
    """
    if n_obs < 2:
        raise ValueError("n_obs must be at least 2")
    var = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr ** 2
    if var <= 0:
        raise ValueError("invalid skew/kurtosis for this Sharpe")
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1) / np.sqrt(var)
    return float(stats.norm.cdf(z))


def deflated_sharpe_ratio(sr: float, n_trials: int, sr_std: float, n_obs: int,
                          skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """Probability that the observed Sharpe ``sr`` beats the expected maximum Sharpe of
    ``n_trials`` unskilled trials (PSR with SR0 = expected_max_sharpe as benchmark).

    This is significance after multiple testing. It does not prove the best
    strategy is real, only that it is unlikely to be the lucky winner of n_trials.

    >>> deflated_sharpe_ratio(0.5, 1, 0.1, 100) > 0.99
    True
    """
    sr0 = expected_max_sharpe(n_trials, sr_std)
    return probabilistic_sharpe_ratio(sr, sr0, n_obs, skew, kurtosis)


# ---------------------------------------------------------------- 10.4
def _check_counts(*vals) -> None:
    for v in vals:
        if v < 0:
            raise ValueError("counts must be non-negative")


def precision(tp: float, fp: float) -> float:
    """P = TP / (TP + FP): how often a 'yes' is right. Returns 0.0 if there are no 'yes'.

    >>> precision(8, 2)
    0.8
    """
    _check_counts(tp, fp)
    d = tp + fp
    return float(tp / d) if d > 0 else 0.0


def recall(tp: float, fn: float) -> float:
    """R = TP / (TP + FN): how many real winners you catch. Returns 0.0 if none exist.

    >>> recall(8, 8)
    0.5
    """
    _check_counts(tp, fn)
    d = tp + fn
    return float(tp / d) if d > 0 else 0.0


def f1_score(tp: float, fp: float, fn: float) -> float:
    """F1 = 2PR / (P + R), the harmonic mean of precision and recall.

    >>> round(f1_score(8, 2, 8), 3)
    0.615
    """
    p, r = precision(tp, fp), recall(tp, fn)
    return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def classification_metrics(y_true, y_pred) -> dict:
    """Confusion counts, accuracy, precision, recall and F1 for 0/1 labels.

    >>> classification_metrics([1, 0, 0, 0], [0, 0, 0, 0])["accuracy"]
    0.75
    """
    t = np.asarray(y_true).astype(bool)
    p = np.asarray(y_pred).astype(bool)
    if t.shape != p.shape or t.ndim != 1 or t.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1-D arrays of equal length")
    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    tn = int(np.sum(~t & ~p))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / t.size,
        "precision": precision(tp, fp),
        "recall": recall(tp, fn),
        "f1": f1_score(tp, fp, fn),
    }


# ---------------------------------------------------------------- 10.5
def _check_transition(P) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("transition matrix must be square")
    if (P < 0).any() or (P > 1).any() or not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("each row of the transition matrix must be probabilities summing to 1")
    return P


def stationary_distribution(P) -> np.ndarray:
    """Long-run share of time spent in each state: pi P = pi.

    >>> stationary_distribution([[0.9, 0.1], [0.2, 0.8]]).round(4).tolist()
    [0.6667, 0.3333]
    """
    P = _check_transition(P)
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1.0))])
    pi = np.abs(pi)
    return pi / pi.sum()


def expected_duration(P) -> np.ndarray:
    """Expected number of periods a regime lasts once entered: 1 / (1 - P_ii).

    >>> expected_duration([[0.9, 0.1], [0.2, 0.8]]).round(2).tolist()
    [10.0, 5.0]
    """
    P = _check_transition(P)
    d = np.diag(P)
    with np.errstate(divide="ignore"):
        return np.where(d < 1.0, 1.0 / (1.0 - d), np.inf)


def _gauss(x, mu, sigma):
    return np.exp(-0.5 * ((x[:, None] - mu[None, :]) / sigma[None, :]) ** 2) / (
        sigma[None, :] * np.sqrt(2 * np.pi))


def hmm_filter(returns, P, means, stds, init=None) -> np.ndarray:
    """Filtered state probabilities P(s_t | r_1..r_t) for a Gaussian HMM.

    Uses only returns up to t, so there is no look-ahead. (Smoothed or Viterbi
    labels use the whole sample and must not be used to trade.)

    >>> p = hmm_filter([0.01, -0.05], [[0.9, 0.1], [0.1, 0.9]], [0.01, -0.04], [0.01, 0.03])
    >>> bool(p[1, 1] > p[1, 0])
    True
    """
    P = _check_transition(P)
    r = np.asarray(returns, dtype=float)
    mu = np.asarray(means, dtype=float)
    sd = np.asarray(stds, dtype=float)
    k = P.shape[0]
    if r.ndim != 1 or r.size == 0:
        raise ValueError("returns must be a non-empty 1-D array")
    if mu.shape != (k,) or sd.shape != (k,):
        raise ValueError("means and stds must have one entry per state")
    if (sd <= 0).any():
        raise ValueError("stds must be positive")
    pi0 = stationary_distribution(P) if init is None else np.asarray(init, dtype=float)
    if pi0.shape != (k,) or (pi0 < 0).any() or not np.isclose(pi0.sum(), 1.0):
        raise ValueError("init must be a probability vector with one entry per state")
    lik = _gauss(r, mu, sd)
    out = np.empty((r.size, k))
    prior = pi0
    for t in range(r.size):
        post = prior * lik[t]
        s = post.sum()
        post = post / s if s > 0 else np.full(k, 1.0 / k)
        out[t] = post
        prior = post @ P
    return out


def fit_gaussian_hmm(returns, n_states: int = 2, n_iter: int = 100, seed: int = 0):
    """Fit a Gaussian HMM with Baum-Welch (EM). Returns (P, means, stds, log_likelihood).

    States are sorted by mean, lowest first. Fit on past data only, then call
    ``hmm_filter`` on new data.

    >>> rng = np.random.default_rng(0)
    >>> x = np.r_[rng.normal(0, 0.01, 300), rng.normal(0, 0.05, 300)]
    >>> P, mu, sd, ll = fit_gaussian_hmm(x, 2)
    >>> bool(sd.max() > 2 * sd.min())
    True
    """
    r = np.asarray(returns, dtype=float)
    k = int(n_states)
    if r.ndim != 1 or r.size < 10:
        raise ValueError("returns must be 1-D with at least 10 observations")
    if k < 2:
        raise ValueError("n_states must be at least 2")
    rng = np.random.default_rng(seed)
    qs = np.quantile(r, (np.arange(k) + 0.5) / k)
    mu = qs + rng.normal(0, r.std() * 0.01, k)
    sd = np.full(k, r.std())
    P = np.full((k, k), 0.1 / (k - 1)) + np.eye(k) * (0.9 - 0.1 / (k - 1))
    pi0 = np.full(k, 1.0 / k)
    n = r.size
    ll_old = -np.inf
    ll = ll_old
    for _ in range(int(n_iter)):
        lik = np.maximum(_gauss(r, mu, sd), 1e-300)
        alpha = np.empty((n, k)); c = np.empty(n)
        a = pi0 * lik[0]; c[0] = a.sum(); alpha[0] = a / c[0]
        for t in range(1, n):
            a = (alpha[t - 1] @ P) * lik[t]
            c[t] = a.sum(); alpha[t] = a / c[t]
        beta = np.ones((n, k))
        for t in range(n - 2, -1, -1):
            beta[t] = (P @ (lik[t + 1] * beta[t + 1])) / c[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = np.zeros((k, k))
        for t in range(n - 1):
            m = alpha[t][:, None] * P * (lik[t + 1] * beta[t + 1])[None, :]
            xi += m / m.sum()
        pi0 = gamma[0]
        P = xi / xi.sum(axis=1, keepdims=True)
        w = gamma.sum(axis=0)
        mu = (gamma * r[:, None]).sum(axis=0) / w
        sd = np.sqrt((gamma * (r[:, None] - mu[None, :]) ** 2).sum(axis=0) / w)
        sd = np.maximum(sd, 1e-8)
        ll = float(np.log(c).sum())
        if abs(ll - ll_old) < 1e-8:
            break
        ll_old = ll
    order = np.argsort(mu)
    return P[np.ix_(order, order)], mu[order], sd[order], ll
