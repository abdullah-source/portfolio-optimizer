# portfolio-optimizer — the explainer

The "teach me" doc. After this you can explain modern portfolio theory, defend
each optimizer, and name the one thing that makes it hard in practice. This is
core quant and finance-interview ground.

---

## 1. The problem

You have a set of assets. You must choose how much to put in each (the
"weights", which sum to 1). Every choice has an expected return and a risk
(volatility). Which weights are best? Markowitz's answer (1952, Nobel Prize):
don't look at assets in isolation, look at the portfolio, because how assets move
together (covariance) matters as much as how each moves alone.

---

## 2. The two ingredients

From historical returns we estimate:
- **mu**: the vector of expected (annualized) returns, one per asset.
- **Sigma**: the covariance matrix, capturing each asset's variance and every
  pair's co-movement.

Then for any weight vector w:
- portfolio return = w . mu
- portfolio variance = w' Sigma w   (volatility = its square root)

Everything is built from these two formulas.

---

## 3. The efficient frontier

Plot every possible portfolio on risk (x) vs return (y) axes. The upper-left
boundary is the **efficient frontier**: for each level of risk, the portfolio
with the highest return. Anything below it is dominated (you could get more
return for the same risk). We trace it by, for each target return, solving
"minimize variance subject to hitting that return and weights summing to 1."

---

## 4. The key portfolios

- **Global minimum-variance**: the single lowest-risk portfolio, ignoring return.
  It depends only on Sigma. A neat property shown in the demo: at this portfolio
  every held asset has equal *marginal* risk, so each asset's risk contribution
  comes out proportional to its weight.
- **Maximum-Sharpe (tangency)**: the portfolio with the best risk-adjusted
  return. The **Sharpe ratio** is (return - risk_free) / volatility, return per
  unit of risk. This is the number professionals optimize, because raw return
  without accounting for risk is meaningless. Geometrically it is where a line
  from the risk-free rate is tangent to the frontier.
- **Risk parity**: instead of equalizing dollars, equalize *risk*. Each asset
  contributes the same amount to total volatility. Popular because it does not
  depend on the hard-to-estimate mu at all (see section 6).

---

## 5. Risk contributions and Euler's theorem (the elegant part)

How much of the portfolio's risk does each asset actually carry? Define the
marginal contribution of asset i as the partial derivative of volatility with
respect to its weight, then multiply by the weight:

```
RC_i = w_i * (Sigma w)_i / sqrt(w' Sigma w)
```

Because volatility is homogeneous of degree 1 in the weights, **Euler's theorem
guarantees the RC_i sum exactly to the total volatility**. So each RC_i is a
true, additive slice of risk, not an approximation. Risk parity is just "choose w
so all RC_i are equal", and the decomposition is what reveals when one asset is
secretly carrying the whole portfolio.

---

## 6. The hard truth: estimating mu

The covariance Sigma is fairly stable and estimable. **Expected returns mu are
not.** They are dominated by noise; a tiny error in mu swings the "optimal"
weights wildly. This is the central practical weakness of mean-variance
optimization, and it is why minimum-variance and risk parity (which lean on
Sigma, not mu) are popular in practice. The synthetic data generator here makes
this concrete: the asset drifts are deliberately set above the factor sampling
noise so expected returns are clean and positive, because if mu comes out
negative a maximum-Sharpe portfolio stops being well defined.

---

## 7. The math and algorithms

- **Closed form** (for teaching): the unconstrained minimum-variance and
  tangency portfolios have exact matrix solutions using Sigma inverse. Fast and
  exact, but they allow short positions and can be extreme.
- **Convex optimization** (for the real constraints): with long-only (weights >=
  0) and sum-to-one constraints there is no closed form, so we use `scipy.optimize`
  (SLSQP). Minimizing variance is a convex quadratic program, so the solution is
  unique and the optimizer is reliable.
- The frontier is just this solve repeated across a grid of target returns.

---

## 8. SWE judgment calls

- **Synthetic data with a factor structure** so the covariance is realistic
  (assets co-move via shared factors, idiosyncratic risk diversifies away), and a
  fixed seed so results and tests are deterministic.
- **Closed-form and numerical paths both provided**, so you can see the exact
  answer and the constrained one and understand the gap the constraint creates.
- **Tests assert financial properties**, not implementation details: weights sum
  to one and respect long-only, min-variance really has the lowest variance,
  max-Sharpe really has the highest Sharpe on the frontier, and risk parity
  really equalizes risk contributions.

---

## 9. Honest limitations

- Historical mu and Sigma are estimates; real allocation needs shrinkage
  (Ledoit-Wolf), robust or Black-Litterman methods, and out-of-sample testing.
- Single period, no transaction costs or turnover constraints, no rebalancing
  schedule beyond the simple backtest.
- Normal-ish risk model: variance ignores fat tails and drawdown risk, which
  matter in crises.

The optimization machinery and the risk decomposition are the substance; the
estimation improvements above are the honest next step and are named so the scope
is clear.
