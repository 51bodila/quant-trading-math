[Home](../../README.md) · Level 06 of 10

# Level 6 · Stochastic calculus

*The math of random paths.*

Tools used in the industry: numpy (Monte Carlo)

**Who needs it:** nobody on the sheet is tied to this level alone, but every role uses it. Developers build Monte Carlo engines on it, traders read option and risk numbers that come from it, risk teams use the square-root-of-time rule daily, and researchers build models on top of it.

Code: [`qtmath/level06_stochastic_calculus.py`](../../qtmath/level06_stochastic_calculus.py) · Tests: [`tests/test_level06.py`](../../tests/test_level06.py)

---

### 6.1 Random walk

$$S_t = S_0 + \sum_{i=1}^{t} X_i, \qquad \operatorname{Var}(S_t - S_0) = t\,\sigma^2$$

**Means:** Distance grows with the square root of time, not with time.

**Where it makes money:** It explains why risk scales with the square root of the horizon.
Step by step: each step has variance 1 (it is +1 or -1). After 100 steps the variance is 100. The typical distance is the square root: sqrt(100) = 10. To double the typical distance you need 4 times as many steps. The same rule scales a daily volatility to a yearly one: multiply by sqrt(252), not by 252.

**Interview:** 100 fair ±1 steps: what is the typical distance from the start?

<details><summary>Show answer</summary>

Each step has mean 0 and variance 1. Steps are independent, so variances add: Var = 100 · 1 = 100. Standard deviation = sqrt(100) = **10**.

</details>

**Code**

```python
from qtmath.level06_stochastic_calculus import random_walk_typical_distance

print(random_walk_typical_distance(100))  # 10.0
```

---

### 6.2 Brownian motion

$$W_t \sim \mathcal{N}(0,\,t), \qquad (dW)^2 = dt$$

**Means:** A continuous random walk with independent steps.

**Where it makes money:** It is the building block of every continuous-time price model.
Step by step: cut one year into 250 steps, so dt = 1/250. Each step dW is normal with variance dt. The sum of 250 steps has variance 250 · (1/250) = 1, so W_1 ~ N(0, 1). Every price path in a Monte Carlo pricer is built from these steps.

**Interview:** Why is (dW)² = dt and not 0?

<details><summary>Show answer</summary>

dW has variance dt, so (dW)² has mean dt. Its variance is 2·dt², which is far smaller than dt. Add up n squared steps: the mean total is n · dt = t and the spread shrinks to 2t²/n. So the sum of squares converges to t. It is not 0 because the path is rough: the steps are of size sqrt(dt), not dt. A smooth path has steps of size dt, so its squares add up to 0. This is why Brownian paths need an extra term in calculus.

</details>

**Code**

```python
from qtmath.level06_stochastic_calculus import simulate_brownian_motion, quadratic_variation

w = simulate_brownian_motion(n_steps=100_000, t=1.0, seed=3)[0]
print(round(quadratic_variation(w), 1))  # 1.0  (sum of (dW)^2 is about t)
```

---

### 6.3 Geometric Brownian motion

$$dS = \mu S\,dt + \sigma S\,dW \quad\Longrightarrow\quad S_t = S_0 \exp\!\Big(\big(\mu - \tfrac{\sigma^2}{2}\big)t + \sigma W_t\Big)$$

**Means:** The solution is S_t = S_0 · exp((μ - σ²/2)t + σW_t). Returns, not price changes, are the random part.

**Where it makes money:** It is the standard stock model and the engine of Monte Carlo pricing.
Step by step: S_0 = 100, μ = 10%, σ = 20%, t = 1 and a typical shock W = 0. The exponent is (0.10 - 0.02) · 1 = 0.08. So S_1 = 100 · e^0.08 = 108.33. The average price is 100 · e^0.10 = 110.52, higher than the typical one, because gains are bigger than losses of the same log size.

**Interview:** Why can a GBM price never go negative?

<details><summary>Show answer</summary>

The price is S_0 times an exponential. An exponential of any real number is positive. So if S_0 > 0, S_t > 0 for every outcome of W_t. Another way: the shock is multiplicative (σS dW). When S is near 0, the moves get small too, so the path cannot cross zero.

</details>

**Code**

```python
from qtmath.level06_stochastic_calculus import gbm_terminal_price, gbm_expected_price

print(round(float(gbm_terminal_price(100, 0.10, 0.20, 1.0, 0.0)), 2))  # 108.33
print(round(gbm_expected_price(100, 0.10, 1.0), 2))                    # 110.52
```

---

### 6.4 Itô's lemma

$$df = \Big(f_t + \mu f_x + \tfrac{1}{2}\sigma^2 f_{xx}\Big)\,dt + \sigma f_x\,dW$$

**Means:** The chain rule for random processes, with an extra ½σ² term.

**Where it makes money:** It is how Black-Scholes is derived, and where volatility drag comes from.
Step by step with μ = 10% and σ = 20%: the log price has a drift of μ - σ²/2 = 0.10 - 0.02 = 0.08. The 2% gap is the volatility drag. A stock that returns 10% on average grows at about 8% per year when compounded.

**Interview:** Apply Itô to f = ln S.

<details><summary>Show answer</summary>

For dS = μS dt + σS dW: f_t = 0, f_x = 1/S, f_xx = -1/S².
Drift: 0 + μS · (1/S) + ½σ²S² · (-1/S²) = μ - σ²/2.
Diffusion: σS · (1/S) = σ.
So d(ln S) = (μ - σ²/2) dt + σ dW. Integrating gives the GBM solution from 6.3.

</details>

**Code**

```python
from qtmath.level06_stochastic_calculus import ito_log_drift, volatility_drag

print(round(ito_log_drift(0.10, 0.20), 4))  # 0.08
print(round(volatility_drag(0.20), 4))      # 0.02
```

---

### 6.5 Martingales and gambler's ruin

$$E[X_{t+1} \mid \text{now}] = X_t, \qquad P(\text{win}) = \frac{i}{N}$$

**Means:** In a fair game no betting system has an edge.

**Where it makes money:** It tells you what luck alone can and cannot do.
Step by step: start with 30, stop at 100 or at 0, fair coin, bet 1 each time. Your expected wealth stays 30 at all times. At the end you hold 100 with probability p and 0 with probability 1 - p, so 100p = 30, p = 30/100 = 30%.

**Interview:** Can doubling your bet after losses beat a fair game?

<details><summary>Show answer</summary>

No. Say the bankroll is 1023 and the first bet is 1. You can survive 10 losses in a row (1+2+...+512 = 1023). The chance of that is (1/2)^10 = 1/1024, and it costs 1023. Otherwise you win 1. Expected result: (1023/1024) · 1 - (1/1024) · 1023 = 0. The betting system only changes the shape of the outcome: many small wins and a rare huge loss. The expected value stays 0, because a sum of fair bets is still a martingale.

</details>

**Code**

```python
from qtmath.level06_stochastic_calculus import gamblers_ruin_win_probability, doubling_strategy_ruin_probability

print(gamblers_ruin_win_probability(30, 100))                  # 0.3
print(round(doubling_strategy_ruin_probability(1023), 6))      # 0.000977
```

---

## Practice with AI

Paste this into Grok Bot, ChatGPT, Claude or Gemini:

```text
You are a quant interviewer. Quiz me on 5 formulas, one at a time:
1. Random walk: Var = t * sigma^2 (100 fair +-1 steps: typical distance 10).
2. Brownian motion: W_t ~ N(0, t) and (dW)^2 = dt.
3. Geometric Brownian motion: S_t = S_0 exp((mu - sigma^2/2) t + sigma W_t).
4. Ito's lemma: df = (f_t + mu f_x + 0.5 sigma^2 f_xx) dt + sigma f_x dW.
5. Martingales and gambler's ruin: start 30, stop at 100 or 0, P(win) = 30%.
Rules: ask ONE question, wait for my answer, then say right or wrong, show the
correct working in plain words, and only then move to the next formula. Start with
a numeric question, then ask a "why" question. After all 5, give me a score and
tell me which formula to review.
```

[← Level 5](../05-time-series/README.md) · [Level 7 →](../07-derivatives/README.md)
