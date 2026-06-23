# portfolio-optimizer

Mean-variance portfolio optimization and risk analytics in Python. Builds the
efficient frontier, finds the key portfolios (minimum-variance, maximum-Sharpe,
risk parity), decomposes risk, and backtests against an equal-weight baseline.

Built by Abdullah Ali.

## What it does

- **Estimate** expected returns and the covariance matrix from a returns series
  (a deterministic synthetic generator is included so it runs offline; an
  optional CSV/yfinance path is documented).
- **Efficient frontier**: the set of portfolios with the highest return for each
  level of risk.
- **Key portfolios**: global minimum-variance, maximum-Sharpe (tangency, both
  long-only and the closed-form unconstrained version), and risk parity.
- **Risk analytics**: volatility, Sharpe, and per-asset risk contributions that
  sum exactly to total volatility (Euler decomposition).
- **Backtest** chosen portfolios vs equal weight.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                       # 21 tests
python -m portopt.cli        # prints the frontier and the key portfolios
```

## Example output

```
EFFICIENT FRONTIER
     return   volatility    Sharpe
     16.62%       23.40%     0.710
     ...
     20.70%       25.61%     0.808   <- max Sharpe near here

MINIMUM-VARIANCE PORTFOLIO
  weights : A0=0.374 A1=0.046 A2=0.380 A3=0.200 A4=0.000 A5=0.000
  risk contrib % : A0=37.4% A1=4.6% A2=38.0% A3=20.0%   (equals weights, by design)
```

## What I learned building this

See [`docs/EXPLAINER.md`](docs/EXPLAINER.md): the mean-variance idea and the
efficient frontier, why the Sharpe ratio is the number that matters, how risk
parity and the Euler risk decomposition work, why estimating expected returns is
the hard part, and the convex-optimization mechanics underneath.
