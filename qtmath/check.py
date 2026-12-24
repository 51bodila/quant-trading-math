"""check_strategy: apply this repo's own math to YOUR returns and get a decision.

Feed it a series of periodic strategy returns (decimals, 0.01 = 1%). It returns
Sharpe, its t-stat and p-value, the Probabilistic and Deflated Sharpe Ratio,
the track record you would need, drawdown, VaR/ES, Kelly sizing and a plain
verdict with the reasons behind it.

This is a statistical sanity check, not proof. A verdict of "edge looks real"
means the numbers pass the thresholds below on this sample; it does not rule
out regime change, look-ahead bias, bad fills or an under-counted ``n_trials``.

Verdict rules (all constants are module level and documented here):

* ``edge looks real``: Sharpe > 0, PSR(0) >= ``REAL_PROB`` (0.975), the deflated
  probability (DSR, or PSR when ``n_trials`` is 1) >= ``REAL_PROB``, at
  least ``MIN_OBS`` (60) effective observations, and a track record at least as long as the
  minimum track record length.
* ``promising but unproven``: Sharpe > 0 and the deflated probability
  >= ``PROMISING_PROB`` (0.80), but the test above is not met.
* ``no evidence of edge``: everything else.

References:
    Bailey, D. & Lopez de Prado, M. (2012), "The Sharpe Ratio Efficient Frontier",
    Journal of Risk 15(2). (PSR, MinTRL)
    Bailey, D. & Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio",
    Journal of Portfolio Management 40(5). (DSR, expected max Sharpe)
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from typing import Optional, Sequence

import numpy as np
from scipy import stats

from .level02_statistics import _bartlett_variance_ratio, sharpe_p_value, sharpe_t_stat
from .level08_portfolio_risk import (
    annualize_sharpe,
    kelly_continuous,
    max_drawdown,
    parametric_es,
    parametric_var,
    sharpe_ratio,
)
from .level10_research_ml import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
)

REAL_PROB = 0.975       # PSR / DSR needed for "edge looks real" (same bar as a two-sided 5% test)
PROMISING_PROB = 0.80   # PSR / DSR needed for "promising but unproven"
MIN_OBS = 60            # fewer observations can never be called "real"
SIGNIFICANCE = 0.05     # p-value level quoted in the reasons

VERDICTS = ("no evidence of edge", "promising but unproven", "edge looks real")


def min_track_record_length(sr: float, sr_benchmark: float, skew: float = 0.0,
                            kurtosis: float = 3.0, confidence: float = 0.95) -> Optional[float]:
    """Observations needed for the PSR to reach ``confidence`` (per-period SR).

    MinTRL = 1 + [1 - skew*SR + (kurtosis-1)/4 * SR^2] * (z_c / (SR - SR*))^2

    Bailey & Lopez de Prado (2012). ``kurtosis`` is raw (3 = normal).
    Returns None when SR <= benchmark (no track record length is enough).

    >>> round(min_track_record_length(0.1, 0.0))
    273
    """
    if sr <= sr_benchmark:
        return None
    var = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr ** 2
    if var <= 0:
        return None
    z = stats.norm.ppf(confidence)
    return float(1.0 + var * (z / (sr - sr_benchmark)) ** 2)


def _drawdown_stats(r: np.ndarray) -> tuple[float, int]:
    """Max drawdown (fraction) and longest time under water (periods)."""
    equity = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    mdd = max_drawdown(equity)
    peaks = np.maximum.accumulate(equity)
    longest = run = 0
    for e, p in zip(equity[1:], peaks[1:]):
        run = run + 1 if e < p else 0
        longest = max(longest, run)
    return mdd, int(longest)


def _inference_sample(r: np.ndarray) -> np.ndarray:
    """Count exact repetitions of every row or the entire history once for inference."""
    # Every change must fall on a block boundary for uniform row duplication.
    # The gcd preserves ordinary ties, including runs of flat returns.
    changes = np.flatnonzero(r[1:] != r[:-1]) + 1
    copies = np.gcd.reduce(changes, initial=r.size)
    sample = r[::copies]
    # A repeated history must restart at the first value and divide the length.
    n = sample.size
    starts = np.flatnonzero(sample[1:n // 2 + 1] == sample[0]) + 1
    for period in starts[n % starts == 0]:
        if np.array_equal(sample[period:], sample[:-period]):
            return sample[:period]
    return sample


def _years(n: float, ppy: float) -> str:
    y = n / ppy
    return f"{y:.1f} years" if y >= 1 else f"{n:.0f} periods"


def check_strategy(returns: Sequence[float], periods_per_year: float = 252,
                   n_trials: int = 1, trials_sharpe_std: Optional[float] = None,
                   risk_free: float = 0.0, confidence: float = 0.95) -> dict:
    """Check a strategy's returns: Sharpe significance, deflation, drawdown, risk, Kelly, verdict.

    Args:
        returns: periodic strategy returns as decimals (0.01 = 1%), at least 10 values.
        periods_per_year: 252 daily, 52 weekly, 12 monthly.
        n_trials: how many strategy variants/parameters you tried before picking this one.
        trials_sharpe_std: std of the ANNUALIZED Sharpe across your trials. Default: the
            standard error of this series' Sharpe, 1/sqrt(n_effective - 1) per period, which is
            the spread of Sharpes from pure noise strategies of the same length.
        risk_free: annual risk-free rate (decimal), subtracted from returns.
        confidence: confidence for VaR/ES and for the minimum track record length.

    Returns a dict with n_obs, n_effective, ann_return, ann_vol, sharpe, sharpe_t, sharpe_p,
    psr, dsr (None if n_trials == 1), min_track_record, max_drawdown,
    longest_drawdown_periods, var/es (historical and parametric, fractions of capital),
    skew, kurtosis (raw), kelly_full, kelly_half, verdict and reasons.
    Risk and performance use the full path. For significance, count exact repeats
    once and discount serial dependence using Level 2's Bartlett variance ratio.
    Using this effective count for PSR and DSR is an approximation. Compare
    min_track_record (in effective observations) with n_effective.

    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> res = check_strategy(rng.normal(0.0, 0.01, 500))
    >>> res["verdict"] in ("no evidence of edge", "promising but unproven", "edge looks real")
    True
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 10:
        raise ValueError("need a 1-D series of at least 10 returns")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns contain NaN or inf")
    if np.any(r <= -1.0):
        raise ValueError("a return of -100% or worse breaks the equity curve")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if int(n_trials) != n_trials or n_trials < 1:
        raise ValueError("n_trials must be an integer >= 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    n_trials = int(n_trials)
    ppy = float(periods_per_year)
    n = int(r.size)

    rf_p = risk_free / ppy
    sd = float(np.std(r, ddof=1))
    if np.ptp(r) == 0:
        raise ValueError("zero volatility: Sharpe undefined")
    full_sr = sharpe_ratio(r, rf_p)
    sr_a = annualize_sharpe(full_sr, ppy)
    sample = _inference_sample(r)
    # Never count negative autocorrelation as extra observations. Rounding
    # down keeps the same integer count in the tests and both verdict gates.
    ratio = max(1.0, _bartlett_variance_ratio(sample))
    n_eff = max(2, math.floor(sample.size / ratio))
    sr_p = sharpe_ratio(sample, rf_p) if sample.size < n else full_sr
    t = float(sharpe_t_stat(sr_p, n_eff))
    p = sharpe_p_value(sr_p, n_eff)
    skew = float(stats.skew(sample, bias=False)) if sample.size > 2 else 0.0
    kurt = float(stats.kurtosis(sample, fisher=False, bias=False)) if sample.size > 3 else 3.0

    def _psr(bench: float) -> float:
        try:
            return probabilistic_sharpe_ratio(sr_p, bench, n_eff, skew, kurt)
        except ValueError:  # skew/kurtosis incompatible with SR: fall back to normal
            return probabilistic_sharpe_ratio(sr_p, bench, n_eff)

    psr = _psr(0.0)
    dsr = None
    sr0_a = 0.0
    if n_trials > 1:
        sd_p = (1.0 / math.sqrt(n_eff - 1) if trials_sharpe_std is None
                else trials_sharpe_std / math.sqrt(ppy))
        sr0_p = expected_max_sharpe(n_trials, sd_p)
        sr0_a = annualize_sharpe(sr0_p, ppy)
        try:
            dsr = deflated_sharpe_ratio(sr_p, n_trials, sd_p, n_eff, skew, kurt)
        except ValueError:
            dsr = deflated_sharpe_ratio(sr_p, n_trials, sd_p, n_eff)
        bench_p = sr0_p
    else:
        bench_p = 0.0
    mintrl = min_track_record_length(sr_p, bench_p, skew, kurt, confidence)

    mdd, dd_len = _drawdown_stats(r)
    hist_var = float(max(0.0, -np.quantile(r, 1.0 - confidence)))
    # Average exactly the worst (1 - confidence) fraction of the sample.
    # Only the needed share of the boundary return counts, even with ties.
    tail_size = (1.0 - confidence) * n
    boundary = math.ceil(tail_size) - 1
    ordered = np.partition(r, boundary)
    tail_sum = ordered[:boundary].sum() + (tail_size - boundary) * ordered[boundary]
    hist_es = float(max(0.0, -tail_sum / tail_size))
    par_var = parametric_var(sd, 1.0, confidence)
    par_es = parametric_es(sd, 1.0, confidence)

    mu_a = float(np.mean(r) * ppy)
    vol_a = sd * math.sqrt(ppy)
    kelly = kelly_continuous(mu_a, risk_free, vol_a)
    cagr = float(np.prod(1.0 + r) ** (ppy / n) - 1.0)

    # ---- verdict
    gate = dsr if dsr is not None else psr
    if (sr_p > 0 and psr >= REAL_PROB and gate >= REAL_PROB and n_eff >= MIN_OBS
            and mintrl is not None and mintrl <= n_eff):
        verdict = VERDICTS[2]
    elif sr_p > 0 and gate >= PROMISING_PROB:
        verdict = VERDICTS[1]
    else:
        verdict = VERDICTS[0]

    # ---- reasons
    span = _years(n, ppy)
    if sr_p < 0 and p < SIGNIFICANCE:
        reasons = [f"Sharpe {sr_a:.2f} over {span} is significantly NEGATIVE (t={t:.1f}, p={p:.3f})."]
    else:
        p1 = float(stats.norm.sf(t))  # one-sided: is the Sharpe above zero?
        sig = "is" if p1 < SIGNIFICANCE else "is not"
        reasons = [f"Sharpe {sr_a:.2f} over {span} {sig} significant at "
                   f"{SIGNIFICANCE:.0%} (t={t:.1f}, one-sided p={p1:.3f})."]
    if sample.size < n:
        reasons.append(f"Exact repeats detected. Significance uses one copy ({sample.size} returns). "
                       "Check the input dates for duplicates.")
    if n_eff < sample.size:
        reasons.append(f"Serial correlation reduces the sample to about {n_eff} effective observations.")
    reasons.append(f"Probabilistic Sharpe: {psr:.0%} chance the true Sharpe is above zero "
                   f"(need {REAL_PROB:.1%}).")
    if dsr is not None:
        reasons.append(f"After {n_trials} trials the luckiest worthless strategy would show a Sharpe "
                       f"near {sr0_a:.2f}; deflated probability is {dsr:.0%}.")
    if n_eff < MIN_OBS:
        reasons.append(f"Only {n_eff} effective observations. The verdict requires at least {MIN_OBS}.")
    if mintrl is None:
        reasons.append("Sharpe is not above the luck benchmark, so no track record length would be enough.")
    elif mintrl > n_eff:
        reasons.append(f"You need {math.ceil(mintrl)} effective observations at this Sharpe. "
                       f"You have {n_eff}.")
    else:
        reasons.append(f"Track record is long enough at {confidence:.1%} confidence. "
                       f"You have {n_eff} effective observations and need {math.ceil(mintrl)}.")
    reasons.append(f"Max drawdown {mdd:.1%}; longest time under water {dd_len} periods.")
    if (kurt > 5 or skew < -1) and par_var < hist_var:
        reasons.append(f"Fat left tail (skew {skew:.2f}, kurtosis {kurt:.1f}): normal VaR "
                       f"{par_var:.1%} understates the historical {hist_var:.1%}.")
    if kelly <= 0:
        reasons.append("Kelly leverage is zero or negative: the sample mean does not justify any bet.")
    else:
        reasons.append(f"Full Kelly is {kelly:.1f}x, but it assumes your measured mean is exact; "
                       f"half Kelly ({kelly / 2:.1f}x) is the usual ceiling.")

    return {
        "n_obs": n,
        "n_effective": n_eff,
        "n_trials": n_trials,
        "ann_return": mu_a,
        "cagr": cagr,
        "ann_vol": vol_a,
        "sharpe": sr_a,
        "sharpe_t": t,
        "sharpe_p": p,
        "psr": psr,
        "dsr": dsr,
        "min_track_record": mintrl,
        "max_drawdown": mdd,
        "longest_drawdown_periods": dd_len,
        "confidence": confidence,
        "var_historical": hist_var,
        "es_historical": hist_es,
        "var_parametric": par_var,
        "es_parametric": par_es,
        "skew": skew,
        "kurtosis": kurt,
        "kelly_full": kelly,
        "kelly_half": kelly / 2.0,
        "verdict": verdict,
        "reasons": reasons,
    }


# ---------------------------------------------------------------- CLI

def _read_series(path: str, column: Optional[str], prices: bool) -> np.ndarray:
    with open(path, newline="") as fh:
        rows = [row for row in csv.reader(fh) if row and any(c.strip() for c in row)]
    if not rows:
        raise ValueError("empty file")
    header = None
    try:
        [float(c) for c in rows[0]]
    except ValueError:
        header, rows = rows[0], rows[1:]
    idx = 0
    if column is not None:
        if column.isdigit():
            idx = int(column)
        elif header and column in header:
            idx = header.index(column)
        else:
            raise ValueError(f"column {column!r} not found")
    elif header and len(header) > 1:
        # take the last column that parses as numbers (usually the value, after a date column)
        for j in range(len(header) - 1, -1, -1):
            try:
                float(rows[0][j])
                idx = j
                break
            except (ValueError, IndexError):
                continue
    vals = np.array([float(r[idx]) for r in rows], dtype=float)
    if prices:
        if np.any(vals <= 0):
            raise ValueError("prices must be positive")
        vals = vals[1:] / vals[:-1] - 1.0
    return vals


def _format_report(res: dict) -> str:
    c = f"{res['confidence']:.0%}"
    dsr = "n/a (1 trial)" if res["dsr"] is None else f"{res['dsr']:.0%}"
    minimum = res["min_track_record"]
    mt = "never at this Sharpe" if minimum is None else f"{math.ceil(minimum)} effective observations"
    lines = [
        f"Verdict: {res['verdict'].upper()}",
        "",
        f"Observations      {res['n_obs']}   effective {res['n_effective']}   trials tried {res['n_trials']}",
        f"Return / Vol      {res['ann_return']:.1%} / {res['ann_vol']:.1%} per year",
        f"Sharpe            {res['sharpe']:.2f}  (t={res['sharpe_t']:.2f}, two-sided p={res['sharpe_p']:.3f})",
        f"PSR / DSR         {res['psr']:.0%} / {dsr}",
        f"Min track record  {mt}",
        f"Max drawdown      {res['max_drawdown']:.1%}  (longest under water {res['longest_drawdown_periods']} periods)",
        f"VaR {c}           {res['var_historical']:.2%} hist / {res['var_parametric']:.2%} normal",
        f"ES  {c}           {res['es_historical']:.2%} hist / {res['es_parametric']:.2%} normal",
        f"Skew / Kurtosis   {res['skew']:.2f} / {res['kurtosis']:.1f}",
        f"Kelly             full {res['kelly_full']:.1f}x, half {res['kelly_half']:.1f}x",
        "",
        "Why:",
    ]
    lines += [f"  - {x}" for x in res["reasons"]]
    lines += ["", "Statistical check, not proof. It cannot see look-ahead bias, costs or regime change."]
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="qtmath-check", description="Check a strategy's returns with qtmath.")
    ap.add_argument("csv", help="CSV file: one column of returns (or prices with --prices)")
    ap.add_argument("--periods", type=float, default=252, help="periods per year (252 daily, 12 monthly)")
    ap.add_argument("--trials", type=int, default=1, help="how many variants you tried before this one")
    ap.add_argument("--trials-sharpe-std", type=float, default=None, help="annualized Sharpe std across trials")
    ap.add_argument("--rf", type=float, default=0.0, help="annual risk-free rate, decimal")
    ap.add_argument("--confidence", type=float, default=0.95)
    ap.add_argument("--prices", action="store_true", help="the column holds prices, not returns")
    ap.add_argument("--column", default=None, help="column name or 0-based index")
    ap.add_argument("--json", action="store_true", help="print raw JSON")
    a = ap.parse_args(argv)
    try:
        series = _read_series(a.csv, a.column, a.prices)
        res = check_strategy(series, a.periods, a.trials, a.trials_sharpe_std, a.rf, a.confidence)
    except (OSError, ValueError) as exc:
        print(f"qtmath-check: {exc}", file=sys.stderr)
        return 2
    if a.json:
        import json
        print(json.dumps(res, indent=2))
    else:
        print(_format_report(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
