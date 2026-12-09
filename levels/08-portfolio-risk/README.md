[Home](../../README.md) · Level 8 of 10

# Level 8 · Portfolio and risk

*how much to bet, how much you can lose*

Tools used in the industry: numpy, cvxpy

**Who needs it:** trader, risk.

Code: [`qtmath/level08_portfolio_risk.py`](../../qtmath/level08_portfolio_risk.py) · Tests: [`tests/test_level08.py`](../../tests/test_level08.py)

---

### 8.1 CAPM

$$E[R_i] = r_f + \beta_i \left(E[R_m] - r_f\right), \qquad \beta_i = \frac{\mathrm{Cov}(R_i, R_m)}{\mathrm{Var}(R_m)}$$

**Means:** Return you should expect just for taking market risk.

**Where it makes money:** Separate real alpha from plain market exposure.
Example: risk-free 3%, market 8%, beta 1.5.
1. Market premium = 8% - 3% = 5%.
2. Expected return = 3% + 1.5 x 5% = 10.5%.
3. If you earned 12%, alpha = 12% - 10.5% = 1.5%. The rest was just market exposure.

**Interview:** What is beta, and what is alpha?

<details><summary>Show answer</summary>

Beta is how much an asset moves when the market moves: covariance with the market divided by market variance. Beta 1.5 means a 1% market move tends to be a 1.5% move in the asset. Alpha is the return left over after you subtract what beta explains: realized return minus CAPM expected return. Working: 12% - (3% + 1.5 x 5%) = 1.5%.

</details>

**Code**
```python
from qtmath.level08_portfolio_risk import capm_expected_return, alpha

exp = capm_expected_return(1.5, 0.03, 0.08)
print(round(exp, 4))                         # 0.105
print(round(alpha(0.12, 1.5, 0.03, 0.08), 4))  # 0.015
```

### 8.2 Fama-French 3-factor

$$R_i - r_f = \alpha + b\ \mathrm{MKT} + s\ \mathrm{SMB} + h\ \mathrm{HML} + \varepsilon$$

**Means:** Market, size and value explain much of stock returns.

**Where it makes money:** Check if your "alpha" is just a size or value tilt.
Example: a fund has b = 1, s = 0.5, h = 0.3. Factors this month: MKT 6%, SMB 2%, HML 3%.
1. Market part: 1 x 6% = 6%.
2. Size part: 0.5 x 2% = 1%.
3. Value part: 0.3 x 3% = 0.9%.
4. Total explained = 7.9%. Only what is left above 7.9% can be called alpha.

**Interview:** Name the factors and what each one captures.

<details><summary>Show answer</summary>

MKT is the market return minus the risk-free rate: general market risk. SMB (small minus big) is the return of small stocks minus big stocks: the size premium. HML (high minus low) is the return of high book-to-market (value) stocks minus low (growth) stocks: the value premium. Regress your returns on the three to get loadings b, s, h and the intercept alpha.

</details>

**Code**
```python
from qtmath.level08_portfolio_risk import fama_french_expected_excess

x = fama_french_expected_excess(0.0, 1.0, 0.5, 0.3, 0.06, 0.02, 0.03)
print(round(x, 4))  # 0.079
# With real data: ols_factor_loadings(excess_returns, factors) -> [alpha, b, s, h]
```

### 8.3 Sharpe ratio

$$SR = \frac{R - r_f}{\sigma}, \qquad SR_{year} = SR_{day} \times \sqrt{252}$$

**Means:** Return per unit of risk.

**Where it makes money:** Daily SR 0.1 is about 1.59 a year.
1. There are about 252 trading days in a year.
2. sqrt(252) is about 15.87.
3. 0.1 x 15.87 = 1.587, which rounds to 1.59.

**Interview:** Why can a high Sharpe strategy still blow up?

<details><summary>Show answer</summary>

Sharpe uses only the average and the standard deviation. It ignores fat tails, skew and hidden risk. A strategy that sells insurance (for example short options) earns small steady gains with a smooth curve and a high Sharpe, then takes one huge loss. Leverage also hides the danger: a high Sharpe with too much size can still be wiped out by one bad move.

</details>

**Code**
```python
from qtmath.level08_portfolio_risk import annualize_sharpe

print(round(annualize_sharpe(0.1), 2))  # 1.59
# From a return series: sharpe_ratio(daily_returns, rf=0.0)
```

### 8.4 Kelly criterion

$$f^* = \frac{bp - q}{b}, \qquad f^* = \frac{\mu - r}{\sigma^2}$$

**Means:** The bet size that maximizes long-run growth.

**Where it makes money:** p = 0.55, even odds: bet 10%. Most pros bet half.
1. Win chance p = 0.55, so q = 1 - 0.55 = 0.45. Even odds means b = 1.
2. f* = (1 x 0.55 - 0.45) / 1 = 0.10, so 10% of capital.
3. Half Kelly is 5%. It gives up some growth for much smaller swings.

**Interview:** Why is full Kelly dangerous in practice?

<details><summary>Show answer</summary>

Kelly assumes you know p and the odds exactly. In real trading the edge is estimated and noisy, and betting more than the true Kelly lowers growth and can cause very deep drawdowns. Full Kelly also has large swings even when the inputs are right. Betting half Kelly keeps about three quarters of the growth with much less risk.

</details>

**Code**
```python
from qtmath.level08_portfolio_risk import kelly_bet_fraction

f = kelly_bet_fraction(0.55, 1.0)
print(round(f, 4), round(f / 2, 4))  # 0.1 0.05
# Continuous version: kelly_continuous(mu, rf, sigma)
```

### 8.5 VaR, ES and drawdown

$$\mathrm{VaR}_{95} = 1.645\ \sigma V, \qquad \mathrm{ES}_{95} = \frac{\sigma\ \varphi(1.645)}{0.05}\ V$$

**Means:** Loss on a bad day, and the average loss beyond it.

**Where it makes money:** $1M, 2% daily vol: VaR $32.9k, ES $41.3k. Max DD = largest peak-to-trough fall.
1. VaR = 1.645 x 0.02 x 1,000,000 = $32,900. On 95% of days you should lose less.
2. phi(1.645) is about 0.1031, so ES = 0.02 x 0.1031 / 0.05 x 1,000,000 = about $41.3k.
3. Max drawdown: on an equity curve 100, 120, 90, 110, 80, 130 the worst fall is from 120 to 80, which is 40/120 = 33.3%.

**Interview:** Why is VaR not enough on its own?

<details><summary>Show answer</summary>

VaR says where the bad 5% starts but not how bad it gets. Two portfolios can have the same VaR and very different losses beyond it. ES (average loss past VaR) covers that, and max drawdown shows the path pain over time. The normal formula also underestimates fat tails.

</details>

**Code**
```python
from qtmath.level08_portfolio_risk import parametric_var, parametric_es, max_drawdown

print(round(parametric_var(0.02, 1_000_000)))  # 32897
print(round(parametric_es(0.02, 1_000_000)))   # 41254
print(round(max_drawdown([100, 120, 90, 110, 80, 130]), 4))  # 0.3333
```

---

## Practice with AI

Paste this into Grok Bot, ChatGPT, Claude or Gemini:

```text
You are a quant interviewer. Quiz me on these 5 formulas one at a time:
1. CAPM (beta and alpha)
2. Fama-French 3-factor (MKT, SMB, HML)
3. Sharpe ratio (and annualizing with sqrt(252))
4. Kelly criterion (and why half Kelly)
5. VaR, expected shortfall and max drawdown
Ask one question, wait for my answer, then say if it is right, show the
correct working step by step, and give a short tip. Use small numbers.
After all 5, tell me which one to review first.
```

[Previous: Level 7](../07-derivatives/README.md) · [Next: Level 9](../09-microstructure-and-execution/README.md)
