"""Command-line entry point: build the moments, run every optimiser, and print
the efficient frontier and the key portfolios.

Run it with:

    python -m portopt.cli                  # synthetic data, fully offline
    python -m portopt.cli --assets 8 --obs 1500
    python -m portopt.cli --risk-free 0.02
    python -m portopt.cli --csv prices.csv # your own returns (see --help)

The output is a self-contained report: the frontier as a table, the three named
portfolios (min-variance, max-Sharpe, risk parity) with their weights and risk
contributions, and a small backtest table comparing them to equal-weight.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .data import generate_returns, estimate_moments
from .optimize import (
    min_variance_weights,
    max_sharpe_weights,
    efficient_frontier,
    risk_parity_weights,
    unconstrained_tangency,
)
from .risk import (
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
    risk_contributions,
    backtest,
)


def _load_returns(args: argparse.Namespace) -> pd.DataFrame:
    """Either read a CSV of returns (or prices) or generate synthetic data."""
    if args.csv:
        df = pd.read_csv(args.csv, index_col=0)
        if args.prices:
            # Convert a price matrix to simple returns and drop the first NaN row.
            df = df.pct_change().dropna()
        return df
    return generate_returns(n_assets=args.assets, n_obs=args.obs, seed=args.seed)


def _fmt_weights(weights: np.ndarray, names: list[str]) -> str:
    return "  ".join(f"{n}={w:6.3f}" for n, w in zip(names, weights))


def _describe(name: str, weights, mu, sigma, names, risk_free) -> None:
    ret = portfolio_return(weights, mu)
    vol = portfolio_volatility(weights, sigma)
    shp = sharpe_ratio(weights, mu, sigma, risk_free)
    rc = risk_contributions(weights, sigma)
    rc_pct = rc / rc.sum() if rc.sum() != 0 else rc

    print(f"\n{name}")
    print("-" * len(name))
    print(f"  weights         : {_fmt_weights(weights, names)}")
    print(f"  expected return : {ret:7.2%}")
    print(f"  volatility      : {vol:7.2%}")
    print(f"  Sharpe          : {shp:7.3f}")
    print(f"  risk contrib %  : {'  '.join(f'{n}={p:5.1%}' for n, p in zip(names, rc_pct))}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Mean-variance portfolio optimisation and risk analytics."
    )
    parser.add_argument("--assets", type=int, default=6, help="number of synthetic assets")
    parser.add_argument("--obs", type=int, default=1000, help="number of synthetic observations")
    parser.add_argument("--seed", type=int, default=42, help="random seed for synthetic data")
    parser.add_argument("--risk-free", type=float, default=0.0, help="annual risk-free rate")
    parser.add_argument("--frontier-points", type=int, default=15, help="points on the frontier")
    parser.add_argument("--csv", type=str, default=None, help="CSV of returns (rows=time, cols=assets)")
    parser.add_argument("--prices", action="store_true", help="treat --csv as prices, not returns")
    args = parser.parse_args(argv)

    returns = _load_returns(args)
    names = list(returns.columns)
    mu, sigma = estimate_moments(returns)
    rf = args.risk_free

    print("=" * 70)
    print("PORTFOLIO OPTIMIZER")
    print("=" * 70)
    print(f"assets        : {len(names)}  ({', '.join(names)})")
    print(f"observations  : {len(returns)}")
    print(f"risk-free     : {rf:.2%}")
    print("\nannualised expected returns:")
    print("  " + "  ".join(f"{n}={m:6.2%}" for n, m in zip(names, mu)))

    # ---- Efficient frontier ------------------------------------------------ #
    frontier = efficient_frontier(mu, sigma, n_points=args.frontier_points, risk_free=rf)
    print("\nEFFICIENT FRONTIER")
    print("-" * 70)
    print(f"  {'return':>9}  {'volatility':>11}  {'Sharpe':>8}")
    for pt in frontier:
        print(f"  {pt.expected_return:9.2%}  {pt.volatility:11.2%}  {pt.sharpe:8.3f}")

    # ---- Key portfolios ---------------------------------------------------- #
    w_mv = min_variance_weights(sigma)
    w_ms = max_sharpe_weights(mu, sigma, risk_free=rf)
    w_rp = risk_parity_weights(sigma)

    _describe("MINIMUM-VARIANCE PORTFOLIO", w_mv, mu, sigma, names, rf)
    _describe("MAXIMUM-SHARPE (TANGENCY) PORTFOLIO", w_ms, mu, sigma, names, rf)
    _describe("RISK-PARITY PORTFOLIO", w_rp, mu, sigma, names, rf)

    # Closed-form unconstrained tangency, for contrast with the long-only one.
    try:
        w_uc = unconstrained_tangency(mu, sigma, risk_free=rf)
        print("\nUNCONSTRAINED TANGENCY (closed form, shorts allowed)")
        print("-" * 52)
        print(f"  weights         : {_fmt_weights(w_uc, names)}")
        print(f"  Sharpe          : {sharpe_ratio(w_uc, mu, sigma, rf):7.3f}")
        print("  (compare with the long-only max-Sharpe above: the no-shorting")
        print("   constraint can only lower the achievable Sharpe.)")
    except RuntimeError as exc:  # pragma: no cover - degenerate covariance only
        print(f"\nunconstrained tangency unavailable: {exc}")

    # ---- Backtest vs equal-weight ----------------------------------------- #
    result = backtest(
        returns,
        {"MinVariance": w_mv, "MaxSharpe": w_ms, "RiskParity": w_rp},
        risk_free=rf,
    )
    print("\nBACKTEST (buy-and-hold weights over the sample, vs equal-weight)")
    print("-" * 70)
    print(result.metrics.to_string())
    print()


if __name__ == "__main__":
    main()
