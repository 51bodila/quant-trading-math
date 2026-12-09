[Home](../../README.md) · Level 4 of 10

# Level 4 · Calculus and optimization

*Find the best decision.*

Tools used in the industry: scipy.optimize, cvxpy

**Who needs it:** the sheet tags roles with levels 1-3, 5, 7-10 (researcher, developer, trader, risk). Level 4 is the toolbox under all of them: every fit, every portfolio and every trained model is an optimization problem.

Code lives in [`qtmath/level04_calculus_optimization.py`](../../qtmath/level04_calculus_optimization.py). Tests: `python -m pytest tests/test_level04.py -q`.

---

### 4.1 Taylor expansion

$$f(x+h) \approx f(x) + f'(x)\ h + \tfrac{1}{2} f''(x)\ h^2$$

**Means.** Approximate any smooth function near a point.

**Where it makes money.** Option P&L is approximately Δ·dS + ½Γ·dS² + Θ·dt. Example with Δ = 0.5, Γ = 0.1, Θ = -0.02 per day, a move dS = 2 and one day passing:
1. Delta part: 0.5 × 2 = 1.0
2. Gamma part: ½ × 0.1 × 2² = 0.2
3. Theta part: -0.02 × 1 = -0.02
4. Total: 1.0 + 0.2 - 0.02 = 1.18

**Interview.** Estimate √101 in your head.

<details><summary>Show answer</summary>

About 10.05. Take f(x) = √x at x = 100. Then f = 10, f′ = 1/(2·10) = 0.05, h = 1.
f(101) ≈ 10 + 0.05 × 1 = 10.05. The second term, ½ × (-1/4000) × 1, is -0.000125, so 10.049875. True value: 10.0498756.
</details>

**Code**
```python
from qtmath.level04_calculus_optimization import sqrt_taylor, option_pnl_taylor

print(round(sqrt_taylor(101, 10), 2))              # 10.05
print(option_pnl_taylor(0.5, 0.1, -0.02, 2.0, 1))  # 1.18
```

### 4.2 Gradient descent

$$\theta \leftarrow \theta - \eta\ \nabla L(\theta)$$

**Means.** Step downhill on the error, again and again.

**Where it makes money.** This is how every machine-learning model is trained. A good signal model is only useful if the fit actually converges. Example: L = θ², so ∇L = 2θ. With η = 0.1 each step multiplies θ by 1 - 0.1 × 2 = 0.8. Start at 1: 0.8, 0.64, 0.512 and so on, toward 0.

**Interview.** What happens if the learning rate η is too big?

<details><summary>Show answer</summary>

It diverges. On L = θ² each step multiplies θ by (1 - 2η). With η = 1.5 the factor is -2, so θ goes 1, -2, 4, -8, 16, -32: it jumps over the minimum and lands farther away each time. It converges only if |1 - 2η| < 1, that is 0 < η < 1. In general the limit is η < 2 / curvature.
</details>

**Code**
```python
from qtmath.level04_calculus_optimization import gradient_descent, gd_converges

grad = lambda t: 2 * t                               # L = theta^2
print(gradient_descent(grad, [1.0], 1.5, 5))         # [-32.]  (diverging)
print(gd_converges(1.5, 2.0), gd_converges(0.1, 2.0))  # False True
```

### 4.3 Lagrange multipliers

$$\nabla f = \lambda\ \nabla g$$

**Means.** Optimize something under a constraint.

**Where it makes money.** Maximum return for a fixed risk or budget. Example: maximize xy with x + y = 10.
1. f = xy and g = x + y. Then ∇f = (y, x) and ∇g = (1, 1).
2. ∇f = λ∇g gives y = λ and x = λ, so x = y.
3. Constraint: 2x = 10, so x = y = 5.
4. Maximum: 5 × 5 = 25.

**Interview.** Maximize xy with x + y = 10.

<details><summary>Show answer</summary>

25, at x = y = 5. Substitution gives the same result: xy = x(10 - x), derivative 10 - 2x = 0, so x = 5.
</details>

**Code**
```python
from qtmath.level04_calculus_optimization import lagrange_max_product

x, y, best = lagrange_max_product(10)
print(x, y, best)   # 5.0 5.0 25.0
```

### 4.4 Mean-variance weights

$$w^* = \frac{1}{\gamma}\ \Sigma^{-1}\mu$$

**Means.** Weights grow with expected return and shrink with risk (Markowitz).

**Where it makes money.** It is the base of portfolio construction. One asset with μ = 10%, volatility 20% (variance 0.04) and risk aversion γ = 2:
1. w = (1/2) × (1/0.04) × 0.10
2. w = 0.5 × 25 × 0.10 = 1.25

Higher μ raises the weight, higher variance lowers it. `mean_variance_weights_budget` adds a "weights sum to 1" constraint with a Lagrange multiplier.

**Interview.** Why does it pile into estimation errors?

<details><summary>Show answer</summary>

Because it multiplies the estimate μ by Σ⁻¹. When two assets are highly correlated, Σ⁻¹ has very large entries, so a tiny change in μ becomes a huge change in weights. Example: two assets with 20% vol, correlation 0.99 and μ = 10% each give weights of about 1.26 each. Change one μ to 10.1% and the weights become about 0.01 and 2.51. The optimizer treats noise in μ as real edge and bets on it. Fixes: shrinkage, constraints, priors.
</details>

**Code**
```python
import numpy as np
from qtmath.level04_calculus_optimization import mean_variance_weights

print(mean_variance_weights([0.10], [[0.04]], gamma=2))   # [1.25]
cov = np.array([[0.04, 0.0396], [0.0396, 0.04]])
print(mean_variance_weights([0.10, 0.101], cov).round(2))  # [0.01 2.51]
```

### 4.5 Convexity and Jensen

$$E[f(X)] \ge f(E[X]) \quad \text{for convex } f$$

**Means.** Averages of curved functions are not the function of the average.

**Where it makes money.** Volatility drag: growth ≈ mean - σ²/2. With a 10% mean and 20% volatility: 0.10 - 0.20²/2 = 0.10 - 0.02 = 0.08, about 8%. A strategy's arithmetic average overstates what your account actually compounds.

**Interview.** +50% then -50%: where are you?

<details><summary>Show answer</summary>

Down 25%. 1.5 × 0.5 = 0.75. The average return is 0%, but the compounded result is -25%.
</details>

**Code**
```python
from qtmath.level04_calculus_optimization import volatility_drag_growth, round_trip_return

print(round(volatility_drag_growth(0.10, 0.20), 2))  # 0.08
print(round(round_trip_return(0.5, -0.5), 2))        # -0.25
```

---

## Practice with AI

Paste this into Grok Bot, ChatGPT, Claude or Gemini:

```text
You are a quant interviewer. Quiz me on 5 formulas, one at a time:
1. Taylor expansion (estimate sqrt(101); option P&L from delta, gamma, theta)
2. Gradient descent (what happens if the learning rate is too big)
3. Lagrange multipliers (maximize xy with x + y = 10)
4. Mean-variance weights w = (1/gamma) * inverse(Sigma) * mu (why it amplifies estimation errors)
5. Convexity and Jensen (volatility drag; +50% then -50%)
Ask one question, wait for my answer, then say if I am right, show the
working step by step, and give a harder follow-up. Only move to the next
formula when I say "next". Use plain words.
```

[Previous: Level 3](../03-linear-algebra/README.md) · [Next: Level 5](../05-time-series/README.md)
