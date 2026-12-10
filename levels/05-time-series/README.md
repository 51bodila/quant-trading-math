[Home](../../README.md) · Level 5 of 10

# Level 5 · Time series

*markets have memory, sometimes*

Tools used in the industry: statsmodels, arch

**Who needs it:** researcher, risk.

---

### 5.1 Log returns

$$
r_t = \ln\!\left(\frac{P_t}{P_{t-1}}\right), \qquad \sigma_{\text{yr}} = \sigma_{\text{day}}\sqrt{252}
$$

**Means:** Returns that add up over time.

**Where it makes money:** 1% daily vol is about 15.9% a year. This is how you put every strategy on the same yearly scale.

1. Daily vol: 0.01.
2. There are about 252 trading days in a year, so multiply by $\sqrt{252} \approx 15.8745$.
3. $0.01 \times 15.8745 = 0.1587$, about 15.9% a year.

**Interview:** Why use log returns, not simple returns?

<details><summary>Show answer</summary>

Log returns add across time: the return over many days is the plain sum of the daily ones. Simple returns must be multiplied. Example: up 10%, then down to the start. Log returns: $+0.0953 - 0.0953 = 0$. Simple returns: $+10\%$ and $-9.09\%$ do not cancel by adding. Log returns are also closer to symmetric and easier to model as normal. For small moves, log and simple returns are almost equal.

</details>

**Code**

```python
from qtmath.level05_time_series import log_returns, annualize_vol

print(log_returns([100, 101]))   # [0.00995033]
print(annualize_vol(0.01))       # 0.15874507866387544
```

---

### 5.2 Autocorrelation

$$
\rho_k = \operatorname{Corr}(r_t,\  r_{t-k})
$$

**Means:** Does today say anything about tomorrow?

**Where it makes money:** Positive: momentum. Negative: mean reversion. Pick the strategy type from the sign.

1. Compute the lag-1 autocorrelation of returns.
2. If $\rho_1 > 0$, a move tends to continue, so follow it.
3. If $\rho_1 < 0$, a move tends to reverse, so fade it.

**Interview:** What does negative lag-1 autocorrelation imply?

<details><summary>Show answer</summary>

An up day tends to be followed by a down day, and the other way round. This is mean reversion at the one-day scale. A fade strategy fits this. It is also seen in bid-ask bounce on tiny time scales. Example: the series $+1, -1, +1, -1, +1, -1$ has $\rho_1 = -0.83$. Costs matter: a weak negative value can vanish after fees.

</details>

**Code**

```python
from qtmath.level05_time_series import autocorrelation

x = [1, -1, 1, -1, 1, -1]
print(autocorrelation(x, 1))     # -0.8333333333333334
```

---

### 5.3 Stationarity (ADF)

$$
\Delta y_t = \alpha + \gamma\  y_{t-1} + \sum_{i=1}^{p} \phi_i\  \Delta y_{t-i} + \varepsilon_t
$$

**Means:** Reject $\gamma = 0$ and the series keeps returning to its mean.

**Where it makes money:** Only stationary spreads can be traded for reversion. Test first, trade second.

1. Regress the change $\Delta y_t$ on the lagged level $y_{t-1}$.
2. Take the t-statistic of $\gamma$.
3. With a constant, the 5% critical value is about $-2.86$.
4. If the statistic is below $-2.86$, reject the unit root. The series is stationary.

**Interview:** Are prices stationary? No. Returns roughly are.

<details><summary>Show answer</summary>

No. Prices wander like a random walk: their mean and variance change over time, and the ADF test does not reject the unit root. Returns (the differences of log prices) have a stable mean and variance, so the test rejects the unit root. That is why models are built on returns, and why a trade on "price returns to its mean" needs a spread that passes the test.

</details>

**Code**

```python
import numpy as np
from qtmath.level05_time_series import adf_test

rng = np.random.default_rng(42)
returns = rng.normal(0, 0.01, 1000)
prices = 100 * np.exp(np.cumsum(returns))
print(adf_test(prices)["stationary_5pct"])    # False
print(adf_test(returns)["stationary_5pct"])   # True
```

---

### 5.4 Cointegration and half-life

$$
s_t = \ln A_t - \beta \ln B_t, \qquad t_{1/2} = -\frac{\ln 2}{\ln(1+\lambda)}
$$

**Means:** Two prices tied together, and how fast their gap closes.

**Where it makes money:** Pairs trading. $\lambda = -0.05$ gives a 13.5-day half-life.

1. The spread follows $\Delta s_t = \lambda\  s_{t-1} + c + \varepsilon_t$.
2. $\lambda = -0.05$ means 5% of the gap closes each day.
3. The gap shrinks by a factor $(1+\lambda) = 0.95$ per day, so half-life $= -\ln 2 / \ln(1+\lambda) = 0.6931 / 0.0513 = 13.51$, about 13.5 days. (The shortcut $-\ln 2/\lambda = 13.9$ is the continuous-time approximation and overstates it; a gap that halves every day, $\lambda=-0.5$, has half-life exactly 1.) For $-2<\lambda\le-1$ the spread flips sign each day while shrinking; the half-life is that of its amplitude. $\lambda\ge0$ or $\lambda\le-2$ is not mean-reverting.
   Cointegration is decided with Engle-Granger: OLS spread, then ADF on it against MacKinnon (2010) critical values (about -3.34 at 5%, not -2.86), because OLS fits the spread to look stationary. Code: `coint_test`, `mackinnon_coint_crit`.
4. Use it to choose the holding period: a 14-day half-life is not a one-day trade.

**Interview:** Correlation vs cointegration: explain the difference.

<details><summary>Show answer</summary>

Correlation says two returns move together day by day. Cointegration says two price levels are tied: a mix of them, the spread, is stationary and keeps coming back. Two stocks can be highly correlated and still drift apart forever. Two others can have low daily correlation and be cointegrated. Pairs trading needs cointegration, because only then the gap has a reason to close.

</details>

**Code**

```python
from qtmath.level05_time_series import half_life

print(half_life(-0.05))          # 13.51...
```

---

### 5.5 GARCH(1,1)

$$
\sigma_t^2 = \omega + \alpha\  \varepsilon_{t-1}^2 + \beta\  \sigma_{t-1}^2, \qquad \bar\sigma^2 = \frac{\omega}{1 - \alpha - \beta}
$$

**Means:** Volatility clusters: calm follows calm, storms follow storms.

**Where it makes money:** Forecast vol for sizing. Long-run variance $= \omega / (1 - \alpha - \beta)$.

1. Take $\omega = 0.00001$, $\alpha = 0.08$, $\beta = 0.9$.
2. $\alpha + \beta = 0.98 < 1$, so the process is stable.
3. Long-run variance $= 0.00001 / 0.02 = 0.0005$.
4. Long-run daily vol $= \sqrt{0.0005} \approx 2.24\%$.
5. Size positions smaller when today's forecast is above this level.

**Interview:** Why does volatility cluster?

<details><summary>Show answer</summary>

News and fear arrive in bunches, and people react to each other: a big move triggers stops, margin calls and hedging, which cause more big moves. Information is absorbed over days, not at once. So a large shock today raises the expected size of tomorrow's moves. GARCH captures this: the $\alpha \varepsilon^2$ term lifts variance after a shock, and $\beta$ makes it fade slowly. The sign of returns stays hard to predict, but their size does not.

</details>

**Code**

```python
from qtmath.level05_time_series import garch_long_run_variance, garch_next_variance

print(garch_long_run_variance(0.00001, 0.08, 0.9))        # 0.0005 (0.00049999...)
print(garch_next_variance(0.00001, 0.08, 0.9, 0.03, 0.0005))  # 0.000532
```

---

## Practice with AI

Paste this into Grok Bot, ChatGPT, Claude or Gemini:

```text
Quiz me on 5 time-series formulas from quant trading, one at a time:
1. log returns and annualized volatility (sigma_day * sqrt(252))
2. autocorrelation (momentum vs mean reversion)
3. stationarity and the ADF test
4. cointegration, spread and half-life (-ln 2 / ln(1 + lambda))
5. GARCH(1,1) and long-run variance omega / (1 - alpha - beta)
Rules: ask ONE question, wait for my answer, then say if I am right,
show the correct working, and ask the next one. Mix numeric questions
and interview questions. Start with formula 1. Keep a score out of 5
and tell me which formula to review at the end.
```

---

[Previous: Level 4](../04-calculus-optimization/README.md) · [Next: Level 6](../06-stochastic-calculus/README.md)
