[Home](../../README.md) · Level 9 of 10

# Level 9 · Microstructure and execution
*where the edge leaks out*

Tools used in the industry: order book data, pandas

**Who needs it:** developer, trader.

---

### 9.1 Spread and mid

$$
\text{mid} = \frac{\text{bid} + \text{ask}}{2}, \qquad
\text{spread} = \frac{\text{ask} - \text{bid}}{\text{mid}} \times 10^{4}\ \text{bps}
$$

**Means:** The fair price, and the cost to cross.

**Where it makes money:** Every round trip pays the spread.
Take bid 99.98 and ask 100.02. Mid = (99.98 + 100.02) / 2 = 100.00. Spread = 0.04 / 100 × 10,000 = 4 bps. Buy at the ask and sell at the bid right away, and you lose the full 4 bps. A strategy must earn more than that on each round trip before it makes anything.

**Interview:** Who earns the spread, and what risk do they take?

<details><summary>Show answer</summary>

The market maker earns it. They quote both sides and collect the spread when one buyer and one seller arrive. The risk is inventory: after one trade they hold a position, and the price can move against them before the other side shows up. They also face adverse selection, meaning the person trading with them may know more than they do.

</details>

**Code**
```python
from qtmath.level09_microstructure import mid_price, spread_bps

print(mid_price(99.98, 100.02))    # 100.0
print(spread_bps(99.98, 100.02))   # 4.0 (bps, up to float rounding)
```

---

### 9.2 Order-book imbalance

$$
I = \frac{Q_{\text{bid}}}{Q_{\text{bid}} + Q_{\text{ask}}}, \qquad
P_{w} = \frac{P_{\text{bid}}\  Q_{\text{ask}} + P_{\text{ask}}\  Q_{\text{bid}}}{Q_{\text{bid}} + Q_{\text{ask}}}
$$

**Means:** Which side of the book is heavier.

**Where it makes money:** A short-term direction signal. A heavy bid (I near 1) often means the next move is up, because the thin ask side runs out first. The weighted mid turns this into a price: P(bid) Q(ask) + P(ask) Q(bid), divided by total size.

**Interview:** Bid 99.98 × 10, ask 100.02 × 30: where is fair value?

<details><summary>Show answer</summary>

Imbalance I = 10 / (10 + 30) = 0.25, so the ask side is heavier. Weighted mid = (99.98 × 30 + 100.02 × 10) / 40 = (2999.4 + 1000.2) / 40 = 99.99. Fair value sits below the plain mid of 100.00, closer to the bid. Many sellers are queued, so the price is more likely to tick down.

</details>

**Code**
```python
from qtmath.level09_microstructure import book_imbalance, weighted_mid

print(book_imbalance(10, 30))                  # 0.25
print(weighted_mid(99.98, 100.02, 10, 30))     # 99.99
```

---

### 9.3 Square-root impact

$$
\frac{\Delta P}{P} \approx Y \ \sigma \sqrt{\frac{Q}{V}}
$$

**Means:** Big orders move price, but less than in proportion.

**Where it makes money:** It tells you the cost of size before you trade. With σ = 2%, an order of 1% of daily volume and Y = 1: impact = 1 × 0.02 × √0.01 = 0.02 × 0.1 = 0.002, about 0.2%. If an edge is worth 0.1% per trade, this order costs more than it earns.

**Interview:** Why split a large order over time?

<details><summary>Show answer</summary>

Impact grows with the square root of size, so cost per share rises as the order gets bigger. Split into 4 pieces of 0.25% of volume, each piece has impact 0.02 × √0.0025 = 0.1%, half of the 0.2% for the whole. The pieces are spread over time so the market can absorb them and the price can recover between them. The price paid for waiting is that the market may drift away while you trade.

</details>

**Code**
```python
from qtmath.level09_microstructure import sqrt_impact

print(sqrt_impact(sigma=0.02, order_size=1, daily_volume=100, y=1.0))  # 0.002
```

---

### 9.4 VWAP, TWAP, shortfall

$$
\text{VWAP} = \frac{\sum_i p_i q_i}{\sum_i q_i}, \qquad
\text{TWAP} = \frac{1}{n}\sum_{i=1}^{n} p_i
$$

**Means:** TWAP = equal slices over time. Shortfall = paper P&L - real P&L.

**Where it makes money:** The benchmarks every execution is judged against. Prices 100 and 101 with volumes 10 and 30: VWAP = (100 × 10 + 101 × 30) / 40 = 4030 / 40 = 100.75, TWAP = 100.50. Shortfall: you decide to buy 100 at 100.00 and get 50 at 100.10 and 50 at 100.30. You paid 50 × 100.10 + 50 × 100.30 = 10,020, the paper cost was 10,000, so shortfall = 20.

**Interview:** When would you trade at TWAP instead of VWAP?

<details><summary>Show answer</summary>

When volume is hard to predict or you do not want your schedule to follow the crowd. TWAP trades the same amount in each time slice, so it is simple and steady. It also makes sense for thin markets with no reliable volume curve, or when you want a predictable, easy-to-explain pattern. VWAP is better when the volume curve is stable and you want to trade when the market is deep.

</details>

**Code**
```python
from qtmath.level09_microstructure import vwap, twap, implementation_shortfall

print(vwap([100, 101], [10, 30]))                                   # 100.75
print(twap([100, 101]))                                             # 100.5
print(round(implementation_shortfall("buy", 100, [100.1, 100.3], [50, 50]), 6))  # 20.0
```

---

### 9.5 Avellaneda-Stoikov

$$
r = s - q\ \gamma\ \sigma^{2}\ (T - t), \qquad
\delta_{\text{bid}} + \delta_{\text{ask}} = \gamma\ \sigma^{2}\ (T - t) + \frac{2}{\gamma}\ln\!\left(1 + \frac{\gamma}{k}\right)
$$

**Means:** Spread = γσ²(T - t) + (2/γ) ln(1 + γ/k).

**Where it makes money:** Market making that skews quotes to get rid of inventory. Take s = 100, q = 5 lots long, γ = 0.1, σ = 2, T - t = 1. The shift is 5 × 0.1 × 4 × 1 = 2, so r = 98. You centre your quotes on 98 instead of 100, which makes your ask more likely to be hit and your bid less likely. Spread with k = 1.5 and the same σ = 2: 0.1 × 4 × 1 + 20 × ln(1.0667) = 0.4 + 1.2908 = 1.6908, so the quotes are 98 ± 0.8454: bid 97.155, ask 98.845.

**Interview:** You are long inventory. How do you move your quotes?

<details><summary>Show answer</summary>

Move both quotes down. The reservation price r falls below the mid by q γ σ² (T - t), so your ask is cheaper and gets filled sooner, while your bid is lower and less likely to buy more. The spread stays the same width, only its centre moves. Higher risk aversion γ, higher volatility σ, or more time left makes the shift larger.

</details>

**Code**
```python
from qtmath.level09_microstructure import reservation_price, optimal_spread, as_quotes

print(reservation_price(100, 5, 0.1, 2, 1))        # 98.0
print(round(optimal_spread(0.1, 2, 1, 1.5), 4))    # 1.6908
bid, ask = as_quotes(100, 5, 0.1, 2, 1, 1.5)
print(round(bid, 3), round(ask, 3))                # 97.155 98.845
```

---

## Practice with AI

Paste this into Grok Bot, ChatGPT, Claude or Gemini:

```text
Quiz me on Level 9 (microstructure and execution) of a quant math course.
The 5 formulas: spread and mid, order-book imbalance and weighted mid,
square-root impact, VWAP / TWAP / implementation shortfall, Avellaneda-Stoikov.
Ask ONE question at a time with small numbers I can do by hand.
Wait for my answer. Then tell me if I am right, show the working step by step,
and ask the next question. Start with 9.1 and go in order. After the fifth,
give me a score and name my weakest formula.
```

[Previous: Level 8](../08-portfolio-risk/README.md) · [Next: Level 10](../10-research-ml/README.md)
