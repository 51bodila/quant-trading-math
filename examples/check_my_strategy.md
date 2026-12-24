# Check my strategy: one worked example

Synthetic data only (2 years of daily returns, seed 8, true Sharpe about 1.0). `examples/synthetic_returns.csv` has one column of returns.

```bash
pip install .
qtmath-check examples/synthetic_returns.csv                 # you tried one idea
qtmath-check examples/synthetic_returns.csv --trials 50     # you picked the best of 50
```

Output with one trial:

```
Verdict: PROMISING BUT UNPROVEN

Observations      504   effective 499   trials tried 1
Return / Vol      19.0% / 16.1% per year
Sharpe            1.18  (t=1.66, two-sided p=0.098)
PSR / DSR         95% / n/a (1 trial)
Min track record  494 effective observations
Max drawdown      15.5%  (longest under water 114 periods)
VaR 95%           1.55% hist / 1.67% normal
ES  95%           1.97% hist / 2.09% normal
Skew / Kurtosis   0.03 / 2.9
Kelly             full 7.3x, half 3.6x

Why:
  - Sharpe 1.18 over 2.0 years is significant at 5% (t=1.7, one-sided p=0.049).
  - Serial correlation reduces the sample to about 499 effective observations.
  - Probabilistic Sharpe: 95% chance the true Sharpe is above zero (need 97.5%).
  - Track record is long enough at 95.0% confidence. You have 499 effective observations and need 494.
  - Max drawdown 15.5%; longest time under water 114 periods.
  - Full Kelly is 7.3x, but it assumes your measured mean is exact; half Kelly (3.6x) is the usual ceiling.

Statistical check, not proof. It cannot see look-ahead bias, costs or regime change.
```

Same returns, `--trials 50`:

```
Verdict: NO EVIDENCE OF EDGE

Observations      504   effective 499   trials tried 50
Return / Vol      19.0% / 16.1% per year
Sharpe            1.18  (t=1.66, two-sided p=0.098)
PSR / DSR         95% / 27%
Min track record  never at this Sharpe
Max drawdown      15.5%  (longest under water 114 periods)
VaR 95%           1.55% hist / 1.67% normal
ES  95%           1.97% hist / 2.09% normal
Skew / Kurtosis   0.03 / 2.9
Kelly             full 7.3x, half 3.6x

Why:
  - Sharpe 1.18 over 2.0 years is significant at 5% (t=1.7, one-sided p=0.049).
  - Serial correlation reduces the sample to about 499 effective observations.
  - Probabilistic Sharpe: 95% chance the true Sharpe is above zero (need 97.5%).
  - After 50 trials the luckiest worthless strategy would show a Sharpe near 1.62; deflated probability is 27%.
  - Sharpe is not above the luck benchmark, so no track record length would be enough.
  - Max drawdown 15.5%; longest time under water 114 periods.
  - Full Kelly is 7.3x, but it assumes your measured mean is exact; half Kelly (3.6x) is the usual ceiling.

Statistical check, not proof. It cannot see look-ahead bias, costs or regime change.
```

The Sharpe does not change; what changes is how lucky it is allowed to be. Prices instead of returns: add `--prices`. Monthly data: `--periods 12`.

### How many observations count?

The checker keeps all 504 rows for returns, volatility, drawdown and historical risk. It estimates 499 effective observations for significance. Duplicating every row or copying the entire series end to end leaves the evidence and verdict unchanged. An exact pattern can also occur in genuine data, so check the dates if you see a repeat warning.

After counting exact repetitions once, the checker divides the remaining count by the [Level 2 Bartlett variance ratio](../qtmath/level02_statistics.py) and rounds down. It caps the count at the number of remaining rows. This estimates the effect of serial correlation on the mean. Applying that same adjustment to PSR and DSR is an approximation. Compare `min_track_record` with `n_effective`.

Historical expected shortfall averages the worst fraction of returns, weighting the last observation as needed. With 99 flat days and one 10% loss, 95% historical VaR is zero and the worst five days average a 2% loss.

From Python or an AI tool (the MCP server exposes it as `check_strategy`):

```python
from qtmath.check import check_strategy
res = check_strategy(my_returns, periods_per_year=252, n_trials=50)
print(res["verdict"], res["reasons"])
```

This is a statistical check, not proof. It cannot see look-ahead bias, costs, or regime change.
