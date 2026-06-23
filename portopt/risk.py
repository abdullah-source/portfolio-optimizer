"""Risk analytics: volatility, Sharpe, per-asset risk contributions, and a
simple backtest comparing chosen portfolios against equal-weight.

These are the numbers you use to *judge* a portfolio after the optimiser hands
you weights. The headline metrics (volatility, Sharpe) describe the portfolio as
a whole; the risk contributions open the hood and show WHERE the risk is coming
from, which is often more revealing than the headline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def portfolio_return(weights: np.ndarray, mu: np.ndarray) -> float:
    """Expected portfolio return: w' mu. With annualised mu this is annual."""
    return float(weights @ mu)


def portfolio_volatility(weights: np.ndarray, sigma: np.ndarray) -> float:
    """Portfolio volatility: sqrt(w' Sigma w).

    Note this is NOT the weighted average of the assets' volatilities. The
    cross terms w_i w_j Sigma_ij can be negative when assets are imperfectly
    correlated, which is precisely how diversification lowers risk below the
    naive average. That single fact is the whole reason portfolio optimisation
    exists.
    """
    var = float(weights @ sigma @ weights)
    return float(np.sqrt(max(var, 0.0)))


def sharpe_ratio(
    weights: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    risk_free: float = 0.0,
) -> float:
    """Sharpe ratio: excess return per unit of volatility.

        (w' mu - r_f) / sqrt(w' Sigma w)

    It is the standard scale-free measure of risk-adjusted performance: how much
    extra return you earn for each unit of risk you take. Higher is better, and
    it is exactly the quantity `max_sharpe_weights` maximises.
    """
    vol = portfolio_volatility(weights, sigma)
    if vol == 0:
        return 0.0
    return (portfolio_return(weights, mu) - risk_free) / vol


def risk_contributions(weights: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Decompose total portfolio volatility into one number per asset.

    The marginal contribution of asset i to volatility is the partial derivative
    of the volatility with respect to w_i:

        MRC_i = (Sigma w)_i / sqrt(w' Sigma w)

    The (total) risk contribution multiplies by the weight held:

        RC_i = w_i * MRC_i = w_i * (Sigma w)_i / sqrt(w' Sigma w)

    The magic property: because volatility is homogeneous of degree 1 in w,
    Euler's theorem guarantees the RC_i sum EXACTLY to the portfolio volatility.
    So each RC_i is a true, additive slice of total risk, not an approximation.
    This is what risk parity equalises and what shows you whether one asset is
    secretly carrying the portfolio's risk.

    Returns an array of risk contributions (same units as volatility), summing
    to the portfolio volatility.
    """
    vol = portfolio_volatility(weights, sigma)
    if vol == 0:
        return np.zeros_like(weights)
    marginal = sigma @ weights  # (Sigma w)_i
    return weights * marginal / vol


@dataclass
class BacktestResult:
    """Outcome of replaying a set of portfolios over a returns matrix."""

    cumulative_returns: pd.DataFrame  # one column per portfolio, growth of $1
    metrics: pd.DataFrame             # per-portfolio summary stats


def backtest(
    returns: pd.DataFrame,
    portfolios: dict[str, np.ndarray],
    risk_free: float = 0.0,
) -> BacktestResult:
    """Replay buy-and-hold-the-weights portfolios over a historical returns
    matrix and compare them, always including an equal-weight benchmark.

    This is deliberately simple: we hold the given weights fixed and let the
    daily asset returns flow through. (A production backtest would rebalance and
    charge transaction costs; the honest-limitations section says so.) The point
    here is to put the optimised portfolios next to the naive 1/N portfolio on
    the same data, because 1/N is a famously tough benchmark to beat out of
    sample.

    Equal-weight is added automatically under the key "EqualWeight" if the
    caller has not supplied it.

    Reported per portfolio: annualised return, annualised volatility, annualised
    Sharpe, total return over the window, and worst peak-to-trough drawdown.
    """
    portfolios = dict(portfolios)  # copy so we do not mutate the caller's dict
    n_assets = returns.shape[1]
    if "EqualWeight" not in portfolios:
        portfolios["EqualWeight"] = np.full(n_assets, 1.0 / n_assets)

    daily = returns.to_numpy()
    cumulative = {}
    rows = []

    for name, w in portfolios.items():
        w = np.asarray(w, dtype=float)
        port_daily = daily @ w                       # portfolio daily returns
        growth = np.cumprod(1.0 + port_daily)        # growth of $1
        cumulative[name] = growth

        ann_return = port_daily.mean() * TRADING_DAYS
        ann_vol = port_daily.std(ddof=1) * np.sqrt(TRADING_DAYS)
        sharpe = (ann_return - risk_free) / ann_vol if ann_vol > 0 else 0.0
        total_return = growth[-1] - 1.0
        peak = np.maximum.accumulate(growth)
        max_drawdown = float((growth / peak - 1.0).min())

        rows.append(
            {
                "portfolio": name,
                "ann_return": round(float(ann_return), 4),
                "ann_volatility": round(float(ann_vol), 4),
                "sharpe": round(float(sharpe), 3),
                "total_return": round(float(total_return), 4),
                "max_drawdown": round(max_drawdown, 4),
            }
        )

    cumulative_df = pd.DataFrame(cumulative, index=returns.index)
    metrics_df = pd.DataFrame(rows).set_index("portfolio")
    return BacktestResult(cumulative_df, metrics_df)
