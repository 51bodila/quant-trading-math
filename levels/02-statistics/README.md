[Home](../../README.md) · Level 2 of 10

# Level 2 · Statistics

*is it real or is it noise?*

Tools used in the industry: statsmodels, scipy

**Who needs it:** researcher, risk.

Code: [`qtmath/level02_statistics.py`](../../qtmath/level02_statistics.py) · Tests: [`tests/test_level02.py`](../../tests/test_level02.py)

---

### 2.1 Standard error

$$
SE = \frac{\sigma}{\sqrt{n}}
$$

**Means.** How uncertain an average is.

**Where it makes money.** It tells you if your average trade is really above zero.

Worked example: a bot makes 0.2% per trade on average. One trade has a standard deviation of 2%. After 100 trades:

1. $SE = 0.02 / \sqrt{100}$
2. $SE = 0.02 / 10 = 0.002$, which is 0.2%.
3. The average (0.2%) is only one standard error from zero. That is not convincing yet.

**Interview.** To halve the error, how much more data do you need?

<details><summary>Show answer</summary>

4x the data. $SE \propto 1/\sqrt{n}$, so $SE/2$ needs $\sqrt{n'} = 2\sqrt{n}$, which means $n' = 4n$. With $\sigma = 0.02$: $n = 100$ gives 0.002, $n = 400$ gives 0.001.

</details>

**Code**

```python
from qtmath.level02_statistics import standard_error

print(standard_error(0.02, 100))  # 0.002
print(standard_error(0.02, 400))  # 0.001  (4x data, half the error)
```

### 2.2 t-stat of a Sharpe

$$
t \approx SR \times \sqrt{T}
$$

**Means.** Signal-to-noise of a return series. SR and T must be in the same period units.

**Where it makes money.** Monthly SR 0.2 over 36 months gives t = 1.2. Not significant.

Worked arithmetic:

1. $\sqrt{36} = 6$
2. $t = 0.2 \times 6 = 1.2$
3. A common bar is $|t| > 2$. So 1.2 is not enough.

**Interview.** Annual Sharpe 1 over 4 years. What is the t-stat?

<details><summary>Show answer</summary>

$t = 1 \times \sqrt{4} = 2$. Borderline: it sits right at the usual bar, so it is not strong proof. To reach $t = 2$ with a Sharpe of 0.5 you would need $T = (2/0.5)^2 = 16$ years.

</details>

**Code**

```python
from qtmath.level02_statistics import sharpe_t_stat

print(sharpe_t_stat(0.2, 36))  # 1.2
print(sharpe_t_stat(1.0, 4))   # 2.0
```

For autocorrelated returns use `sharpe_t_stat_autocorr(returns)` (Lo 2002): trending returns give a smaller t.

### 2.3 OLS regression

$$
\beta = (X^{\top} X)^{-1} X^{\top} y
$$

With one variable this becomes $\beta = \dfrac{\mathrm{Cov}(x, y)}{\mathrm{Var}(x)}$.

**Means.** The best-fit linear weights.

**Where it makes money.** Hedge ratios, factor exposures, signal weights.

Worked example with $x = [1,2,3,4,5]$ and $y = [2,4,5,4,5]$:

1. Means: $\bar{x} = 3$, $\bar{y} = 4$.
2. $\sum (x - \bar{x})(y - \bar{y}) = 6$.
3. $\sum (x - \bar{x})^2 = 10$.
4. $\beta = 6 / 10 = 0.6$. To hedge one unit of $y$ you hold 0.6 units of $x$.

**Interview.** Derive the one-variable $\beta$ from scratch.

<details><summary>Show answer</summary>

Minimise the squared error $S(a, b) = \sum (y_i - a - b x_i)^2$.

1. $\partial S / \partial a = 0$ gives $a = \bar{y} - b \bar{x}$.
2. $\partial S / \partial b = 0$ gives $\sum x_i (y_i - a - b x_i) = 0$.
3. Put $a$ in: $\sum (x_i - \bar{x})(y_i - \bar{y}) = b \sum (x_i - \bar{x})^2$.
4. So $b = \mathrm{Cov}(x, y) / \mathrm{Var}(x)$.

</details>

**Code**

```python
from qtmath.level02_statistics import ols_beta_one_variable

x = [1, 2, 3, 4, 5]
y = [2, 4, 5, 4, 5]
print(round(ols_beta_one_variable(x, y), 2))  # 0.6
```

### 2.4 Correlation and R²

$$
\rho = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \  \sigma_Y}
\qquad
R^2 = 1 - \frac{SS_{res}}{SS_{tot}}
$$

**Means.** How tightly two series move together, and how much variance a model explains.

**Where it makes money.** In markets a tiny R² can still be a real, tradable edge.

Worked example: a signal explains 1% of daily return variance, so $R^2 = 0.01$ and $\rho = 0.1$. That looks weak. But it can still be a small, steady edge if it is real and repeated over many trades. Check it with the standard error (2.1), not by eye.

**Interview.** X is symmetric around 0. What is Corr(X, X²)? Are they independent?

<details><summary>Show answer</summary>

Corr(X, X²) = 0, yet they are not independent.

1. $\mathrm{Cov}(X, X^2) = E[X^3] - E[X]\ E[X^2]$.
2. X is symmetric around 0, so $E[X] = 0$ and $E[X^3] = 0$.
3. So the covariance is 0, and so is the correlation.
4. But if you know X, you know X² exactly. Correlation only sees straight-line links.

</details>

**Code**

```python
import numpy as np
from qtmath.level02_statistics import correlation

x = np.array([-2, -1, 0, 1, 2.0])
print(correlation(x, x**2))  # 0.0
```

### 2.5 Multiple testing

$$
P(\geq 1 \text{ false win}) = 1 - (1 - \alpha)^{N}
$$

**Means.** Test enough ideas and some pass by luck.

**Where it makes money.** 20 tests at 5% gives a 64% chance of at least one fake winner. Knowing this stops you from trading a lucky backtest.

Worked arithmetic:

1. Chance that one test does not fake a win: $1 - 0.05 = 0.95$.
2. Chance that all 20 stay clean: $0.95^{20} \approx 0.358$.
3. Chance of at least one fake winner: $1 - 0.358 = 0.642$, about 64%.

**Interview.** Why is your best backtest overstated?

<details><summary>Show answer</summary>

You picked it because it was the best of many. The best of N noisy results is biased upward, even if every idea is worthless. With 20 tests at 5% you expect $20 \times 0.05 = 1$ fake winner. Fixes: count every test you ran, use a stricter bar such as Bonferroni ($\alpha / N$, here 0.25%), and confirm on data the search never touched.

</details>

**Code**

```python
from qtmath.level02_statistics import prob_at_least_one_false_win

print(round(prob_at_least_one_false_win(20, 0.05), 2))  # 0.64
```

---

## Practice with AI

Copy this into Grok Bot, ChatGPT, Claude or Gemini:

```text
You are a quant interview coach. Quiz me on these 5 statistics formulas, one at a time:
2.1 Standard error: SE = sigma / sqrt(n)
2.2 t-stat of a Sharpe: t ~ SR * sqrt(T)
2.3 OLS regression: beta = (X'X)^-1 X'y, and beta = Cov(x,y)/Var(x)
2.4 Correlation and R^2
2.5 Multiple testing: 1 - (1 - alpha)^N
Rules: ask one question, wait for my answer, then say if it is right,
show the working step by step, and ask the next one. Start with easy
number questions, then harder "why" questions. Keep a score out of 5
and tell me which formula to review. Use plain words.
```

[Previous: Level 1](../01-probability/README.md) · [Home](../../README.md) · [Next: Level 3](../03-linear-algebra/README.md)
