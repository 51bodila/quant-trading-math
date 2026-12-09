[Home](../../README.md) · Level 1 of 10

# Level 1 · Probability

*the language of uncertainty*

Tools used in the industry: numpy, scipy.stats

**Who needs it:** quant researcher (levels 1, 2, 5, 10), quant developer (1 to 3, 9), quant trader (1, 7, 8, 9), risk quant (2, 3, 5, 8). Everyone starts here.

All code below lives in [`qtmath/level01_probability.py`](../../qtmath/level01_probability.py) and is tested in `tests/test_level01.py`.

---

### 1.1 Bayes' rule

$$P(A \mid B) = \frac{P(B \mid A)\ P(A)}{P(B)}$$

**Means.** Update a belief when new evidence arrives.

**Where it makes money.** Update the odds that the regime changed after a news print.

Worked example. Say a regime change has a 10% prior. A bad news print shows up 80% of the time when the regime really changed, and 20% of the time when it did not.
1. Chance of a print AND a change: 0.8 x 0.10 = 0.08.
2. Chance of a print AND no change: 0.2 x 0.90 = 0.18.
3. Chance of a print at all: 0.08 + 0.18 = 0.26.
4. New belief: 0.08 / 0.26 = 0.31. The odds of a change went from 10% to 31%.

**Interview.** A test is 99% accurate and 1% of people are sick. You test positive. What is P(sick)?

<details><summary>Show answer</summary>

Take 10,000 people.
1. Sick: 1% = 100. The test catches 99% of them: 99 true positives.
2. Healthy: 9,900. The test is wrong on 1%: 99 false positives.
3. Positives in total: 99 + 99 = 198.
4. P(sick | positive) = 99 / 198 = **50%**.

Same thing in the formula: 0.99 x 0.01 / (0.99 x 0.01 + 0.01 x 0.99) = 0.0099 / 0.0198 = 0.5.
</details>

**Code**

```python
from qtmath.level01_probability import bayes_posterior

print(bayes_posterior(prior=0.01, p_pos_given_a=0.99, p_pos_given_not_a=0.01))
# 0.5
print(round(bayes_posterior(0.10, 0.80, 0.20), 2))
# 0.31
```

---

### 1.2 Linearity of expectation

$$E[X + Y] = E[X] + E[Y]$$

**Means.** The average of a sum is the sum of averages, even if they depend on each other.

**Where it makes money.** Expected P&L of a book = sum of each position's expected P&L.

Worked example. A book holds 1 lot of A (expected P&L 100) and 2 lots of B (expected P&L 50 per lot).
1. A: 1 x 100 = 100.
2. B: 2 x 50 = 100.
3. Book: 100 + 100 = 200.
4. It does not matter whether A and B move together. The sum of the averages is still the average of the sum.

**Interview.** Randomly shuffle n cards. How many cards do you expect to land in their own original spot?

<details><summary>Show answer</summary>

1. Give each card an indicator: 1 if it is in its own spot, 0 if not.
2. Each card lands in its own spot with probability 1/n, so its expected indicator is 1/n.
3. The indicators are dependent, but linearity does not care.
4. Sum over n cards: n x 1/n = **1**. For any n.
</details>

**Code**

```python
from qtmath.level01_probability import expected_fixed_points, expected_portfolio_pnl

print(expected_fixed_points(52))
# 1.0
print(expected_portfolio_pnl([1, 2], [100.0, 50.0]))
# 200.0
```

---

### 1.3 Variance

$$\mathrm{Var}(X) = E[X^2] - \left(E[X]\right)^2$$

**Means.** How widely outcomes spread around the average.

**Where it makes money.** $\mathrm{Var}(X+Y) = \mathrm{Var}\ X + \mathrm{Var}\ Y + 2\ \mathrm{Cov}(X,Y)$ is why diversification works.

Worked example. Two assets, each with variance 0.04 (20% volatility), covariance 0.02 (correlation 0.5). Hold half of each.
1. Variance of the plain sum: 0.04 + 0.04 + 2 x 0.02 = 0.12.
2. Half of each scales variance by 0.5 x 0.5 = 0.25: 0.25 x 0.12 = 0.03.
3. Volatility of the mix: square root of 0.03 = 17.3%, less than the 20% of either asset alone.
4. If the covariance were 0 the mix would be 14.1%. Lower correlation, bigger saving.

**Interview.** What is the variance of one fair die roll?

<details><summary>Show answer</summary>

1. E[X] = (1+2+3+4+5+6) / 6 = 3.5.
2. E[X squared] = (1+4+9+16+25+36) / 6 = 91/6 = 15.1667.
3. Var = 91/6 - 3.5 squared = 15.1667 - 12.25 = 2.9167 = **35/12, about 2.92**.
</details>

**Code**

```python
from qtmath.level01_probability import variance, variance_of_sum

print(round(variance([1, 2, 3, 4, 5, 6]), 2))
# 2.92
print(round((0.25 * variance_of_sum(0.04, 0.04, 0.02)) ** 0.5, 3))
# 0.173
```

---

### 1.4 Total expectation

$$E[X] = E\big[\ E[X \mid Y]\ \big] = \sum_y P(Y=y)\ E[X \mid Y=y]$$

**Means.** Average over scenarios, weighted by how likely each one is.

**Where it makes money.** Price a trade by weighting its payoff in each market regime.

Worked example. A trade makes +10 in a calm regime (70% likely) and loses 20 in a stressed regime (30% likely).
1. Calm: 0.7 x 10 = 7.
2. Stressed: 0.3 x (-20) = -6.
3. Expected payoff: 7 - 6 = 1.

**Interview.** How many rolls of a die do you expect until the first 6?

<details><summary>Show answer</summary>

Let E be the answer. Condition on the first roll.
1. With probability 1/6 it is a 6 and you used 1 roll.
2. With probability 5/6 you used 1 roll and start over: 1 + E.
3. E = 1/6 x 1 + 5/6 x (1 + E) = 1 + 5/6 E.
4. So E/6 = 1 and E = **6**. In general, 1/p.
</details>

**Code**

```python
from qtmath.level01_probability import expected_trials_until_success, total_expectation

print(expected_trials_until_success(1 / 6))
# 6.0
print(total_expectation([0.7, 0.3], [10, -20]))
# 1.0
```

---

### 1.5 Key distributions

$$\text{Geometric: } E = \frac{1}{p} \qquad \text{Poisson: } P(k) = \frac{\lambda^k e^{-\lambda}}{k!} \qquad \text{Normal: } 68\% \ /\  95\% \ /\  99.7\%$$

**Means.** The shapes randomness usually takes.

**Where it makes money.** Poisson for order arrivals. Normal for returns, but real returns have fatter tails.

Worked example. Orders arrive at 3 per second on average (Poisson, lambda = 3).
1. Chance of exactly 2 orders in a second: 3 squared x e^-3 / 2 = 9 x 0.0498 / 2 = 0.224.
2. Chance of at most 2: P(0) + P(1) + P(2) = 0.0498 + 0.1494 + 0.2240 = 0.423.
3. For returns, a normal says 99.7% of days fall within 3 standard deviations. Real markets break that more often than the normal predicts.

**Interview.** How many rolls do you expect until you have seen all 6 faces?

<details><summary>Show answer</summary>

Coupon collector. Wait for each new face in turn.
1. First new face: p = 6/6, wait 1 roll.
2. Second: p = 5/6, wait 6/5 = 1.2 rolls.
3. Third: 6/4 = 1.5. Fourth: 6/3 = 2. Fifth: 6/2 = 3. Sixth: 6/1 = 6.
4. Total: 1 + 1.2 + 1.5 + 2 + 3 + 6 = **14.7**. Same as 6 x (1 + 1/2 + 1/3 + 1/4 + 1/5 + 1/6).
</details>

**Code**

```python
from qtmath.level01_probability import coupon_collector_expectation, poisson_pmf, normal_coverage

print(round(coupon_collector_expectation(6), 1))
# 14.7
print(round(poisson_pmf(2, 3.0), 3), [round(normal_coverage(k), 3) for k in (1, 2, 3)])
# 0.224 [0.683, 0.954, 0.997]
```

---

## Practice with AI

Paste this into Grok Bot, ChatGPT, Claude or Gemini:

```text
You are my quant interview coach. Quiz me on Level 1 (probability), one formula at a time:
1. Bayes' rule
2. Linearity of expectation
3. Variance
4. Total expectation
5. Key distributions (geometric, Poisson, normal, coupon collector)
For each formula: explain it in two plain sentences, show the worked number from the money example,
then ask me the interview question and WAIT for my answer. Grade it, show the exact step I missed if I
am wrong, and give me one similar question with new numbers. After all five, give me a 5-question
check and a short list of what to revise. This is for learning, not investment advice.
```

[Home](../../README.md) · Next: [Level 2 · Statistics](../02-statistics/README.md)
