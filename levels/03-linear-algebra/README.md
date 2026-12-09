[Home](../../README.md) · Level 3 of 10

# Level 3 · Linear algebra

*how everything moves together*

Tools used in the industry: numpy.linalg, scikit-learn

**Who needs it:** researcher (levels 1, 2, 5, 10), developer (1-3, 9), trader (1, 7, 8, 9), risk (2, 3, 5, 8).

Code for this level: [`qtmath/level03_linear_algebra.py`](../../qtmath/level03_linear_algebra.py). Tests: [`tests/test_level03.py`](../../tests/test_level03.py).

---

### 3.1 Covariance matrix

$$
\Sigma_{ij} = \mathrm{Cov}(r_i, r_j)
$$

**Means.** A table of how every pair of assets moves together. The diagonal holds the variances. The off-diagonal cells hold how two assets move together.

**Where it makes money.** It is the input to every portfolio and risk model. A bad Σ gives bad weights and bad risk numbers.

Step by step: stack your returns as a table with one row per day and one column per asset. Subtract each column's mean. Multiply the table by its own transpose. Divide by T - 1.

**Interview.** Why must Σ be positive semi-definite?

<details><summary>Show answer</summary>

For any weights w, the number wᵀΣw is the variance of a portfolio. A variance cannot be negative. So wᵀΣw ≥ 0 for every w, and that is exactly the definition of positive semi-definite. Same thing in eigenvalues: all eigenvalues of Σ are ≥ 0. A "covariance matrix" with a negative eigenvalue would let you build a portfolio with negative risk.

</details>

**Code**

```python
import numpy as np
from qtmath.level03_linear_algebra import covariance_matrix, is_positive_semidefinite

returns = np.random.default_rng(2).normal(size=(50, 6))   # 50 days, 6 assets
sigma = covariance_matrix(returns)
print(sigma.shape)                    # (6, 6)
print(is_positive_semidefinite(sigma))  # True
```

---

### 3.2 Portfolio variance

$$
\sigma_p^2 = w^\top \Sigma \, w
$$

**Means.** Total risk of a portfolio from its weights and Σ.

**Where it makes money.** 2 assets, 20% vol each, ρ = 0.5, 50/50: portfolio vol = 17.3%.

Step by step:

1. Covariance of the pair: 0.5 × 0.20 × 0.20 = 0.02.
2. Σ = [[0.04, 0.02], [0.02, 0.04]].
3. wᵀΣw = 0.5² × 0.04 + 0.5² × 0.04 + 2 × 0.5 × 0.5 × 0.02 = 0.01 + 0.01 + 0.01 = 0.03.
4. √0.03 = 0.1732, so 17.3%.

Each asset alone has 20% vol. Mixing them gives 17.3%. The risk went down with no change in the assets.

**Interview.** When does adding an asset lower risk?

<details><summary>Show answer</summary>

When ρ < 1. Take two assets with equal vol σ and weights 50/50. Portfolio vol = σ × √((1 + ρ) / 2). At ρ = 1 this is σ, no gain. At ρ = 0.5 it is 0.866σ. At ρ = 0 it is 0.707σ. At ρ = -1 it is 0. The cross term 2 w₁ w₂ ρ σ₁ σ₂ is the only place correlation enters, so any ρ below 1 makes the sum smaller than the weighted average of the vols.

</details>

**Code**

```python
from qtmath.level03_linear_algebra import covariance_from_vols_corr, portfolio_volatility

sigma = covariance_from_vols_corr([0.2, 0.2], [[1, 0.5], [0.5, 1]])
vol = portfolio_volatility([0.5, 0.5], sigma)
print(round(vol, 3))   # 0.173
```

---

### 3.3 Eigenvalues and PCA

$$
\Sigma = Q \Lambda Q^\top, \qquad \text{share}_k = \frac{\lambda_k}{\sum_i \lambda_i}
$$

**Means.** Find the few hidden drivers behind many series. Each eigenvector is one driver. Its eigenvalue says how much variance it explains.

**Where it makes money.** The first component of stocks is roughly the market. For yield curves the first three are level, slope and curvature. You can hedge or trade these few drivers instead of hundreds of series.

Step by step with 10 stocks where every pair has correlation 0.5:

1. The biggest eigenvalue is λ₁ = 1 + (10 - 1) × 0.5 = 5.5.
2. The sum of all eigenvalues is the trace, which is 10.
3. Share = 5.5 / 10 = 55%.
4. The matching eigenvector has the same weight on every stock. That is the "market".

**Interview.** What does the first principal component of a stock universe mean?

<details><summary>Show answer</summary>

It is the direction in which the stocks move together the most. In a stock universe all loadings usually have the same sign, so it is an equal-ish weighted basket: the market factor. Its share is the fraction of total variance that one "market" number explains. With 10 stocks at ρ = 0.5 it is 5.5 / 10 = 55%. The later components are spread, sector and style bets, and they are orthogonal to the first.

</details>

**Code**

```python
import numpy as np
from qtmath.level03_linear_algebra import pca_components

n = 10
corr = np.full((n, n), 0.5) + 0.5 * np.eye(n)
shares, loadings = pca_components(corr, k=1)
print(round(float(shares[0]), 2))   # 0.55
```

---

### 3.4 Inverse and conditioning

$$
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}
$$

**Means.** A large κ means Σ⁻¹ blows up small errors. Noise in the data gets multiplied by about κ.

**Where it makes money.** It explains why raw optimizer weights explode on noisy data. Check κ before you trust any optimizer output.

Step by step: two assets with correlation 0.99 and unit variance.

1. Eigenvalues are 1 + 0.99 = 1.99 and 1 - 0.99 = 0.01.
2. κ = 1.99 / 0.01 = 199.
3. A 1% error in the inputs can become about a 199% error in the weights.

**Interview.** Why is your optimizer unstable with 500 assets?

<details><summary>Show answer</summary>

Because with N = 500 and, say, T = 250 days, the sample Σ has rank at most T - 1 = 249. It has at least 251 eigenvalues equal to zero, so κ is infinite and Σ cannot be inverted. Even with T slightly above N, the smallest eigenvalues are tiny and noisy, so κ is huge. The optimizer needs Σ⁻¹, and it puts big long and short positions on exactly the directions that are only noise. Fix: more data, fewer assets, a factor model, or shrinkage (3.5).

</details>

**Code**

```python
from qtmath.level03_linear_algebra import condition_number, min_variance_weights

sigma = [[1, 0.99], [0.99, 1]]
print(round(condition_number(sigma), 1))   # 199.0

nasty = [[0.04, 0.0419], [0.0419, 0.0441]]
print(min_variance_weights(nasty).round(1))  # [ 7.3 -6.3]
```

---

### 3.5 Shrinkage

$$
\hat{\Sigma} = \delta F + (1 - \delta) S
$$

**Means.** Blend the noisy sample matrix S with a simple target F (Ledoit-Wolf). δ is how much you trust the simple target.

**Where it makes money.** More stable weights and risk estimates.

Step by step: S = [[1, 0.8], [0.8, 1]], F = identity, δ = 0.5.

1. 0.5 × F = [[0.5, 0], [0, 0.5]].
2. 0.5 × S = [[0.5, 0.4], [0.4, 0.5]].
3. Sum = [[1, 0.4], [0.4, 1]]. The correlation went from 0.8 to 0.4.

**Interview.** Explain the bias-variance trade-off.

<details><summary>Show answer</summary>

The sample matrix S is unbiased: on average it equals the truth. But with limited data it has high variance: it changes a lot from sample to sample, and its extreme eigenvalues are too extreme. The target F is biased (it ignores real structure) but it has almost no variance. Blending them gives up a little bias to cut a lot of variance. The total error (bias squared plus variance) falls for a well chosen δ. Ledoit-Wolf picks δ from the data: more assets and less history gives a larger δ.

</details>

**Code**

```python
import numpy as np
from qtmath.level03_linear_algebra import shrink_covariance

S = np.array([[1.0, 0.8], [0.8, 1.0]])
F = np.eye(2)
print(shrink_covariance(S, F, 0.5))
# [[1.  0.4]
#  [0.4 1. ]]
```

---

## Practice with AI

Paste this into Grok Bot, ChatGPT, Claude or Gemini:

```text
You are my quant interviewer. Quiz me on these 5 formulas, one at a time:
3.1 Covariance matrix: why must it be positive semi-definite?
3.2 Portfolio variance: 2 assets, 20% vol each, rho = 0.5, 50/50 weights, what is the portfolio vol?
3.3 Eigenvalues and PCA: what does the first principal component of a stock universe mean?
3.4 Inverse and conditioning: why is an optimizer unstable with 500 assets?
3.5 Shrinkage: explain the bias-variance trade-off.
Rules: ask one question, then wait for my answer. Do not give the answer first.
Then tell me what I got right, what I missed, and give the correct working in plain words.
After each answer, ask a harder follow-up on the same formula. Then move to the next formula.
At the end, give me a score out of 5 and tell me which formula to study again.
```

---

[← Level 2 · Statistics](../02-statistics/README.md) · [Level 4 →](../04-calculus-optimization/README.md)
