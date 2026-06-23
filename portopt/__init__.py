"""portopt: mean-variance portfolio optimization and risk analytics.

A small, readable library for the classic Markowitz problem and its modern
cousins (maximum-Sharpe, risk parity), plus the risk analytics you need to
judge a portfolio. Built to be correct, well-tested, and to explain the math
as it goes.

Public surface:

    from portopt import (
        generate_returns,            # deterministic synthetic returns
        estimate_moments,            # mean vector + covariance matrix
        min_variance_weights,        # long-only minimum-variance portfolio
        max_sharpe_weights,          # long-only tangency portfolio
        efficient_frontier,          # the frontier as a set of points
        risk_parity_weights,         # equal-risk-contribution portfolio
        unconstrained_tangency,      # closed-form (teaching) solution
        portfolio_volatility,        # sqrt(w' S w), annualised
        sharpe_ratio,
        risk_contributions,          # per-asset contribution to total risk
        backtest,                    # compare portfolios vs equal-weight
    )
"""

from __future__ import annotations

from .data import generate_returns, estimate_moments
from .optimize import (
    min_variance_weights,
    max_sharpe_weights,
    efficient_frontier,
    risk_parity_weights,
    unconstrained_tangency,
    FrontierPoint,
)
from .risk import (
    portfolio_volatility,
    portfolio_return,
    sharpe_ratio,
    risk_contributions,
    backtest,
    BacktestResult,
)

__all__ = [
    "generate_returns",
    "estimate_moments",
    "min_variance_weights",
    "max_sharpe_weights",
    "efficient_frontier",
    "risk_parity_weights",
    "unconstrained_tangency",
    "FrontierPoint",
    "portfolio_volatility",
    "portfolio_return",
    "sharpe_ratio",
    "risk_contributions",
    "backtest",
    "BacktestResult",
]

__version__ = "0.1.0"
