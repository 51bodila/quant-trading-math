[Home](../../README.md) · Level 10 of 10

# Level 10 · Research and machine learning

*the art of not fooling yourself*

Tools used in the industry: scikit-learn, xgboost, hmmlearn

Code for this level: [`qtmath/level10_research_ml.py`](../../qtmath/level10_research_ml.py). Tests: [`tests/test_level10.py`](../../tests/test_level10.py).

## Who needs it

Researcher (levels 1, 2, 5, 10). Developer (1-3, 9). Trader (1, 7, 8, 9). Risk (2, 3, 5, 8). Level 10 is the filter for everything you built in levels 1 to 9: it tells you which results are real.

---

### 10.1 Backtest biases

$$
\text{signal at } t \;\rightarrow\; \text{trade at } t+1
$$

**Means.** Look-ahead, survivorship, data snooping, missing costs.

**Where it makes money.** These are the four leaks behind most fake backtests. Fixing them does not add profit. It stops you from trading a strategy that never worked.

- Look-ahead: the signal uses data you would not have had yet. Trade it one bar later and the edge often vanishes.
- Survivorship: you test only the assets that still exist today. The dead ones were the losers.
- Data snooping: you try many ideas and keep the best one (see 10.3).
- Missing costs: every trade pays spread and fees. A strategy that flips often can lose all its edge there.

Worked example. A "signal" that is the sign of the same bar's return, on 5,000 bars of random noise with 1% volatility:

1. Traded on the same bar (look-ahead), the average return is +0.8% per bar.
2. Traded on the next bar (the honest way), it is -0.01% per bar.
3. The edge was never there. It was the look-ahead.

**Interview.** Name three ways a backtest can lie.

<details><summary>Show answer</summary>

1. Look-ahead bias: using information that was not known at decision time (a close price used to trade at that close, restated data, a label built from future bars). Fix: signal at t, trade at t + 1.
2. Survivorship bias: the data contains only assets that survived. Delisted losers are missing, so average returns look better. Example: survivors return +10% and +6%, but with two dead assets at -50% and -30% the full universe averages -16%. The bias is 8% - (-16%) = 24 points.
3. Data snooping (many trials): test 100 ideas and the best one looks good by luck. Fix: deflated Sharpe (10.3).
4. Missing costs: spread, fees, slippage and market impact are ignored.

</details>

**Code.**

```python
import numpy as np
from qtmath.level10_research_ml import strategy_returns, survivorship_bias

r = np.random.default_rng(1).normal(0, 0.01, 5000)
sig = np.sign(r)                                    # peeks at the same bar
print(round(strategy_returns(sig, r, lag=0).mean(), 4))   # 0.008   (fake)
print(round(strategy_returns(sig, r, lag=1).mean(), 4))   # -0.0001 (honest)
print(survivorship_bias([0.10, 0.06, -0.50, -0.30], [True, True, False, False]))  # 0.24
```

---

### 10.2 Walk-forward validation

$$
\text{train [past]} \;\rightarrow\; \text{test [next block]} \;\rightarrow\; \text{roll}
$$

**Means.** Always test on data the model has never seen. Purge overlapping labels.

**Where it makes money.** It is the only honest estimate of out-of-sample performance. You fit on a block of the past, score on the block right after it, then slide forward and repeat. Every test block is used once and never leaks into an earlier training block.

Worked example with 10 samples, a train window of 5, a test window of 2 and a purge of 1:

1. Fold 1: train on samples 0 to 3 (sample 4 is purged), test on 5 and 6.
2. Roll forward by 2. Fold 2: train on 2 to 5 (sample 6 is purged), test on 7 and 8.
3. The purge removes the train samples whose labels look ahead into the test block.

**Interview.** Why is shuffled k-fold wrong for time series?

<details><summary>Show answer</summary>

Shuffling mixes future rows into the training set. The model then learns from data that comes after the rows it is tested on, which is look-ahead. Returns and labels also overlap in time and are autocorrelated, so a test row has near-copies in the training set. The score looks great and the live result does not. Use walk-forward splits, purge training rows whose labels overlap the test block, and add an embargo (a small gap) after it if features are autocorrelated.

</details>

**Code.**

```python
from qtmath.level10_research_ml import walk_forward_splits

for train, test in walk_forward_splits(10, 5, 2, purge=1):
    print(train.tolist(), test.tolist())
# [0, 1, 2, 3] [5, 6]
# [2, 3, 4, 5] [7, 8]
```

---

### 10.3 Deflated Sharpe

$$
SR_0 = \sigma(SR)\left[(1-\gamma)\ \Phi^{-1}\!\left(1-\frac{1}{N}\right) + \gamma\ \Phi^{-1}\!\left(1-\frac{1}{Ne}\right)\right]
$$

Here $N$ is the number of strategies tried, $\gamma \approx 0.5772$ is the Euler-Mascheroni constant and $\Phi^{-1}$ is the inverse normal CDF.

**Means.** The Sharpe the luckiest of N worthless tries would show.

**Where it makes money.** With N = 50 and $\sigma(SR) = 0.5$, you must beat 1.14.

1. $\Phi^{-1}(1 - 1/50) = \Phi^{-1}(0.98) = 2.054$
2. $\Phi^{-1}(1 - 1/(50e)) = \Phi^{-1}(0.99264) = 2.439$
3. $SR_0 = 0.5 \times [(1 - 0.5772) \times 2.054 + 0.5772 \times 2.439] = 0.5 \times [0.868 + 1.408] = 1.14$

A best Sharpe of 1.0 out of 50 tries is below the luck line. It is not evidence of an edge.

**Interview.** You tested 100 strategies. Is the best one real?

<details><summary>Show answer</summary>

Not on its raw Sharpe. With N = 100 and $\sigma(SR) = 0.5$, pure luck is expected to give a best Sharpe of about 1.27 (Φ⁻¹(0.99) = 2.326 and Φ⁻¹(1 - 1/(100e)) = 2.680, so SR0 = 0.5 × [0.4228 × 2.326 + 0.5772 × 2.680] = 1.27). Real only if the best Sharpe clearly beats that number. Then ask for the deflated Sharpe probability, a walk-forward test and a small, honest count of everything you tried (including the ideas you dropped).

</details>

**Code.**

```python
from qtmath.level10_research_ml import expected_max_sharpe, deflated_sharpe_ratio

print(round(expected_max_sharpe(50, 0.5), 2))    # 1.14
print(round(expected_max_sharpe(100, 0.5), 2))   # 1.27
# probability that a per-period Sharpe of 0.3 over 250 bars beats the expected best of 100 unskilled tries (significance after multiple testing, not proof it is real)
print(round(deflated_sharpe_ratio(0.3, 100, 0.1, 250), 3))  # 0.766
```

---

### 10.4 Precision, recall, F1

$$
P = \frac{TP}{TP+FP}, \qquad R = \frac{TP}{TP+FN}, \qquad F_1 = \frac{2PR}{P+R}
$$

**Means.** How often your "yes" is right, and how many real winners you catch.

**Where it makes money.** Use them to judge meta-labeling filters that decide take or skip. A filter with high precision skips bad trades. A filter with high recall keeps most good trades. F1 balances the two.

Worked example: the filter says "take" 10 times and is right 8 times (TP = 8, FP = 2). There were 16 good trades in total, so 8 were missed (FN = 8).

1. $P = 8 / (8 + 2) = 0.8$
2. $R = 8 / (8 + 8) = 0.5$
3. $F_1 = 2 \times 0.8 \times 0.5 / 1.3 = 0.615$

**Interview.** Accuracy is 99%. Why can the model still be useless?

<details><summary>Show answer</summary>

Classes are imbalanced. If only 1% of bars are real winners, a model that always says "skip" is 99% accurate and catches zero winners: recall = 0 and F1 = 0. Accuracy rewards the common class. Look at precision, recall, F1 and the profit per taken trade instead.

</details>

**Code.**

```python
from qtmath.level10_research_ml import f1_score, classification_metrics

print(round(f1_score(8, 2, 8), 3))   # 0.615
m = classification_metrics([1] + [0] * 99, [0] * 100)
print(m["accuracy"], m["recall"])    # 0.99 0.0
```

---

### 10.5 Regime models (HMM)

$$
P(s_t \mid s_{t-1}) = A, \qquad A_{ij} = P(s_t = j \mid s_{t-1} = i)
$$

**Means.** Hidden market states, inferred from returns.

**Where it makes money.** Switch strategies on and off by regime. For example, run trend following in a calm, trending state and sit out in a wild, choppy one.

Worked example with the transition matrix $A = \begin{pmatrix} 0.9 & 0.1 \\ 0.2 & 0.8 \end{pmatrix}$:

1. Expected stay in state 1: $1/(1 - 0.9) = 10$ bars. State 2: $1/(1 - 0.8) = 5$ bars.
2. Long-run share of time: $\pi = (2/3,\; 1/3)$, because $\pi A = \pi$.
3. Each new return updates the state probabilities with Bayes' rule (level 1).

**Interview.** How do you avoid look-ahead when labeling regimes?

<details><summary>Show answer</summary>

Use filtered probabilities, P(state at t given returns up to t), never smoothed or Viterbi labels. Those use the whole sample, so each label already "knows" the future. Also fit the HMM parameters only on data before the period you trade (refit on a rolling or expanding window), and act on the label one bar later.

</details>

**Code.**

```python
from qtmath.level10_research_ml import stationary_distribution, expected_duration, hmm_filter

A = [[0.9, 0.1], [0.2, 0.8]]
print(stationary_distribution(A).round(3))   # [0.667 0.333]
print(expected_duration(A).round(1))         # [10.  5.]
p = hmm_filter([0.01, -0.05], [[0.9, 0.1], [0.1, 0.9]], [0.01, -0.04], [0.01, 0.03])
print(p.round(3))                            # [[0.923 0.077] [0.    1.   ]]
```

---

## Apply it to your own strategy

Deflated Sharpe (10.3) together with the Sharpe t-stat (2.2) and the drawdown and Kelly formulas (8.4, 8.5) are combined in one command: `qtmath-check my_returns.csv --trials 20`. It also reports the **minimum track record length** (Bailey and López de Prado, 2012): how many observations you need before a Sharpe this size is significant. See [the worked example](../../examples/check_my_strategy.md).

## Practice with AI

Paste this prompt into Grok Bot, ChatGPT, Claude or Gemini:

```text
Quiz me on 5 ideas from research and machine learning for trading, one at a time.
1. Backtest biases (look-ahead, survivorship, data snooping, missing costs)
2. Walk-forward validation (and why shuffled k-fold is wrong)
3. Deflated Sharpe: SR0 = sigma(SR) * [(1-g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N*e))]
4. Precision, recall, F1
5. Regime models (HMM) and how to avoid look-ahead
Rules: ask one question, wait for my answer, then say right or wrong, show the working
in plain words, and give me a harder variant with new numbers. Start with number 1.
After all 5, list my weak spots and ask me the one I got wrong again.
```

[Previous: Level 9](../09-microstructure-and-execution/README.md) · [Home](../../README.md)
