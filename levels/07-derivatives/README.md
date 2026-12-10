[Home](../../README.md) · Level 7 of 10

# Level 7 · Derivatives

*pricing the future*

Tools used in the industry: py_vollib, QuantLib

**Who needs it:** trader (levels 1, 7, 8, 9). Everyone else can read it to see how options are priced.

All code below lives in `qtmath/level07_derivatives.py`. Example used everywhere: spot S = 100, strike K = 100, rate r = 5%, volatility σ = 20%, time T = 1 year.

---

### 7.1 Black-Scholes

$$C = S\ N(d_1) - K e^{-rT} N(d_2)$$

$$d_1 = \frac{\ln(S/K) + (r + \sigma^2/2)\ T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

**Means:** the fair price of a European call if the stock moves like a smooth random walk with constant volatility. $N$ is the normal CDF.

**Where it makes money:** S = K = 100, r = 5%, σ = 20%, T = 1: call = 10.45. Compare this price with the market quote.
1. $d_1 = (\ln 1 + (0.05 + 0.02) \cdot 1) / 0.2 = 0.35$
2. $d_2 = 0.35 - 0.2 = 0.15$
3. $N(0.35) = 0.6368$, $N(0.15) = 0.5596$
4. $C = 100 \cdot 0.6368 - 100 \cdot e^{-0.05} \cdot 0.5596 = 63.68 - 53.23 = 10.45$

**Interview:** What are the model's assumptions, and which fail first?

<details><summary>Show answer</summary>

Assumptions: constant volatility, constant rate, log-normal returns (no jumps), continuous trading with no costs, no dividends by default (pass `q=` for a continuous dividend yield, Merton), no arbitrage, European exercise.
The first to fail are constant volatility (the smile, see 7.4) and no jumps (gaps on news and crashes). Costs and discrete hedging also bite in practice. Short-dated out-of-the-money options show the failure most.

</details>

**Code:**
```python
from qtmath.level07_derivatives import black_scholes_call

call = black_scholes_call(S=100, K=100, r=0.05, sigma=0.2, T=1)
print(round(call, 2))   # 10.45
```

---

### 7.2 Put-call parity

$$C - P = S - K e^{-rT}$$

**Means:** a call and a put with the same strike and expiry are locked together. Know one, you know the other.

**Where it makes money:** same example: put = 10.45 - 100 + 95.12 = 5.57.
1. $K e^{-rT} = 100 \cdot e^{-0.05} = 95.12$
2. $P = C - S + K e^{-rT} = 10.45 - 100 + 95.12 = 5.57$

If the market breaks the link, the gap is a risk-free profit before costs.

**Interview:** Given a call price, find the put. Spot the arbitrage.

<details><summary>Show answer</summary>

Given C = 10.45, S = K = 100, r = 5%, T = 1: P = 10.45 - 100 + 95.12 = 5.57.
Arbitrage: if the market put trades at 4.57 (cheaper than 5.57), then $C - P - S + Ke^{-rT} = 10.45 - 4.57 - 100 + 95.12 = 1.00 > 0$. Calls are rich versus puts. Sell the call, buy the put, buy the stock, borrow $95.12$ to fund it. At expiry the package pays exactly zero, and you keep the 1.00 today. If the gap is negative, do the opposite trades.

</details>

**Code:**
```python
from qtmath.level07_derivatives import put_from_call, parity_gap

print(round(put_from_call(10.45, S=100, K=100, r=0.05, T=1), 2))        # 5.57
print(round(parity_gap(10.45, 4.57, S=100, K=100, r=0.05, T=1), 2))     # 1.0
```

---

### 7.3 The Greeks

$$\Delta = \frac{\partial V}{\partial S}, \quad \Gamma = \frac{\partial^2 V}{\partial S^2}, \quad \Theta = \frac{\partial V}{\partial t}, \quad \nu = \frac{\partial V}{\partial \sigma}$$

**Means:** how the option price reacts to each risk: price of the stock, curvature, time passing, and volatility.

**Where it makes money:** hedge with them. In the example above, Δ = N(d₁) = 0.64.
1. $N(d_1) = N(0.35) = 0.6368$
2. One call moves about 0.64 per 1.00 move in the stock.
3. To hedge 1,000 long calls, short $0.6368 \times 1000 = 637$ shares.

**Interview:** Why is gamma highest at the money near expiry?

<details><summary>Show answer</summary>

Gamma is the speed at which delta changes: $\Gamma = \phi(d_1) / (S\sigma\sqrt{T})$.
At the money, $d_1 \approx 0$, so the normal density $\phi$ is at its peak. As T shrinks, $\sqrt{T}$ in the denominator shrinks, so gamma grows. Near expiry an ATM option flips from delta about 0 to delta about 1 over a tiny price range, so delta changes extremely fast there. Far in or out of the money, delta is stuck near 0 or 1 and gamma is near zero.

</details>

**Code:**
```python
from qtmath.level07_derivatives import delta, gamma, vega, theta

print(round(delta(100, 100, 0.05, 0.2, 1), 2))   # 0.64
print(round(gamma(100, 100, 0.05, 0.2, 1), 4))   # 0.0188
print(round(vega(100, 100, 0.05, 0.2, 1), 2))    # 37.52 (per 1.00 of vol)
print(round(theta(100, 100, 0.05, 0.2, 1), 2))   # -6.41 (per year)
```

---

### 7.4 Implied volatility

$$\sigma_{\text{imp}} \text{ such that } \mathrm{BS}(\sigma_{\text{imp}}) = \text{market price}$$

**Means:** the volatility the market is pricing in. You cannot solve for it in closed form, so you search numerically.

**Where it makes money:** compare implied vs realized vol to find rich or cheap options.
1. Market call price: 10.45, so implied vol is 20%.
2. Measure the stock's realized vol, for example 15% over the last month.
3. Implied 20% is above realized 15%: options look rich. Implied below realized: options look cheap.

**Interview:** What is the volatility smile and why does it exist?

<details><summary>Show answer</summary>

If Black-Scholes were right, implied vol would be the same for every strike. In real markets it is not: it forms a smile or a skew (in equities, usually higher for low strikes).
Why: real returns have fat tails and jumps, and volatility moves with price. Investors also pay up for downside protection, and dealers charge more for options that are costly to hedge. Higher implied vol on far strikes is the market's way of pricing the tails that Black-Scholes ignores.

</details>

**Code:**
```python
from qtmath.level07_derivatives import implied_vol

iv = implied_vol(10.45, S=100, K=100, r=0.05, T=1)
print(round(iv, 3))   # 0.2
```

---

### 7.5 Gamma P&L

$$\text{P\&L} \approx \tfrac{1}{2}\ \Gamma\  S^2 \left(\sigma_{\text{realized}}^2 - \sigma_{\text{implied}}^2\right) dt$$

**Means:** a delta-hedged option wins when realized vol beats implied vol, and loses when it does not.

**Where it makes money:** this is the core of volatility trading. Example for one day, Γ = 0.0188, S = 100, implied 20%, realized 30%, dt = 1/252:
1. $\tfrac{1}{2} \cdot 0.0188 \cdot 100^2 = 94.0$
2. $\sigma^2_{\text{realized}} - \sigma^2_{\text{implied}} = 0.09 - 0.04 = 0.05$
3. $94.0 \cdot 0.05 / 252 = 0.0186$ per option for the day (small per day; it adds up over many days and contracts).

**Interview:** You are long gamma and the market goes flat. What happens?

<details><summary>Show answer</summary>

You lose money. Realized vol is near 0, so the formula gives $-\tfrac{1}{2}\Gamma S^2 \sigma_{\text{implied}}^2\  dt$. That is exactly the theta (time decay) you pay each day, and there are no moves to rebalance into. Long gamma pays off only when the stock moves more than the daily break-even move $S \sigma_{\text{imp}} \sqrt{dt}$ (about 1.26 here).

</details>

**Code:**
```python
from qtmath.level07_derivatives import gamma, gamma_pnl, breakeven_move

g = gamma(100, 100, 0.05, 0.2, 1)
print(round(gamma_pnl(g, 100, 0.30, 0.20, 1 / 252), 4))   # 0.0186
print(round(breakeven_move(0.20, 100, 1 / 252), 2))       # 1.26
```

---

## Practice with AI

Paste this into Grok Bot, ChatGPT, Claude or Gemini:

```text
You are my quant tutor. Quiz me on 5 formulas from options math, one at a time:
1) Black-Scholes call price, 2) put-call parity, 3) the Greeks (delta, gamma, theta, vega),
4) implied volatility, 5) gamma P&L.
Rules: ask one question and wait for my answer. Use numbers like S = K = 100, r = 5%,
sigma = 20%, T = 1. After I answer, say if I am right, show the working step by step,
and then ask the next question. Make each question a bit harder. Start with formula 1.
```

[Previous: Level 6](../06-stochastic-calculus/README.md) · [Home](../../README.md) · [Next: Level 8](../08-portfolio-risk/README.md)
