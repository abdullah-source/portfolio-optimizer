"""The optimisers: Markowitz mean-variance, maximum-Sharpe, the efficient
frontier, and risk parity.

The objects of the game. A portfolio is a weight vector w (one weight per
asset). Given expected returns mu and covariance Sigma:

    expected return   = w' mu
    variance          = w' Sigma w
    volatility        = sqrt(w' Sigma w)

Markowitz's insight (1952, the foundation of modern portfolio theory) is that
you should not pick assets one at a time by their own return and risk. You pick
the *combination*, because correlations let a basket have lower risk than its
parts. The set of "best possible" risk/return trade-offs is the EFFICIENT
FRONTIER: for each target return, the lowest-variance portfolio that achieves
it.

Constraints used throughout (the realistic, textbook setup):

    sum(w) = 1     fully invested (weights are fractions of capital)
    w >= 0         long-only (no short selling, no leverage)

These make the feasible set a simplex and the problem a convex quadratic
program, so a local optimum is the global optimum and SLSQP finds it reliably.

For teaching, `unconstrained_tangency` gives the closed-form solution when you
DROP the long-only constraint. With only the budget constraint, calculus and a
Lagrange multiplier give an exact formula, no solver required. Comparing the two
shows what the inequality constraints actually cost you.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class FrontierPoint:
    """One point on the efficient frontier."""

    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe: float


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _portfolio_variance(w: np.ndarray, sigma: np.ndarray) -> float:
    return float(w @ sigma @ w)


def _budget_constraint() -> dict:
    """sum(w) = 1. SLSQP wants constraints as functions that equal zero."""
    return {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}


def _equal_weight_start(n: int) -> np.ndarray:
    """A neutral, feasible starting point for the solver: 1/N in everything.
    It satisfies both the budget and long-only constraints, so the optimiser
    begins inside the feasible region."""
    return np.full(n, 1.0 / n)


def _bounds(n: int, long_only: bool) -> list[tuple]:
    """Per-weight box constraints. Long-only clamps each weight to [0, 1];
    otherwise we allow a generous [-1, 1] so shorts are possible but leverage
    stays bounded enough for the solver to behave."""
    return [(0.0, 1.0) if long_only else (-1.0, 1.0) for _ in range(n)]


# --------------------------------------------------------------------------- #
# Minimum-variance portfolio
# --------------------------------------------------------------------------- #
def min_variance_weights(sigma: np.ndarray, long_only: bool = True) -> np.ndarray:
    """The global minimum-variance portfolio: the single lowest-risk fully
    invested portfolio, ignoring expected returns entirely.

    Why it matters: it is the leftmost tip of the efficient frontier and the one
    portfolio that needs no return forecast at all (only the covariance, which
    we estimate far more reliably than the mean). It is a genuinely useful,
    forecast-free baseline.

    We minimise w' Sigma w subject to sum(w) = 1 (and w >= 0 if long-only).
    """
    n = sigma.shape[0]
    result = minimize(
        fun=_portfolio_variance,
        x0=_equal_weight_start(n),
        args=(sigma,),
        method="SLSQP",
        bounds=_bounds(n, long_only),
        constraints=[_budget_constraint()],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"min-variance optimisation failed: {result.message}")
    return _clean(result.x)


# --------------------------------------------------------------------------- #
# Maximum-Sharpe (tangency) portfolio
# --------------------------------------------------------------------------- #
def max_sharpe_weights(
    mu: np.ndarray,
    sigma: np.ndarray,
    risk_free: float = 0.0,
    long_only: bool = True,
) -> np.ndarray:
    """The maximum-Sharpe (a.k.a. tangency) portfolio: the feasible portfolio
    with the best risk-adjusted return.

        Sharpe(w) = (w' mu - r_f) / sqrt(w' Sigma w)

    Geometrically it is where a line drawn from the risk-free rate is tangent to
    the efficient frontier; every investor who can also hold cash should hold
    some mix of cash and exactly this portfolio (the two-fund separation
    theorem). That is why it is the single most important point on the frontier.

    Sharpe is a ratio, not a quadratic, so this is not a plain QP. We maximise it
    by minimising its negative with SLSQP. The objective is scale-sensitive near
    w = 0, so starting from equal weight (volatility safely positive) keeps the
    solver well-behaved.
    """
    n = sigma.shape[0]

    def neg_sharpe(w: np.ndarray) -> float:
        vol = np.sqrt(_portfolio_variance(w, sigma))
        if vol < 1e-12:  # guard against divide-by-zero at degenerate points
            return 1e6
        return -(w @ mu - risk_free) / vol

    result = minimize(
        fun=neg_sharpe,
        x0=_equal_weight_start(n),
        method="SLSQP",
        bounds=_bounds(n, long_only),
        constraints=[_budget_constraint()],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"max-Sharpe optimisation failed: {result.message}")
    return _clean(result.x)


# --------------------------------------------------------------------------- #
# Efficient frontier
# --------------------------------------------------------------------------- #
def efficient_frontier(
    mu: np.ndarray,
    sigma: np.ndarray,
    n_points: int = 25,
    risk_free: float = 0.0,
    long_only: bool = True,
) -> list[FrontierPoint]:
    """Trace the efficient frontier.

    Method: scan target returns from the minimum-variance portfolio's return up
    to the highest single-asset expected return. For each target, solve

        minimise   w' Sigma w
        subject to w' mu = target,  sum(w) = 1,  (w >= 0)

    i.e. the lowest-risk way to hit that return. Sweeping the target traces the
    whole curve. We start the lower end at the min-variance return (anything
    below it is on the inefficient lower branch and not worth plotting), and cap
    the upper end at max(mu) because no long-only portfolio can expect more than
    its best asset.

    Each point also carries its Sharpe ratio so callers can find the tangency
    portfolio by simply taking the max-Sharpe point on the returned frontier.
    """
    n = sigma.shape[0]

    w_min = min_variance_weights(sigma, long_only=long_only)
    ret_min = float(w_min @ mu)
    ret_max = float(np.max(mu)) if long_only else float(np.max(mu)) * 1.5

    # Avoid a degenerate single-point range.
    if ret_max <= ret_min:
        ret_max = ret_min + abs(ret_min) * 0.5 + 1e-4

    targets = np.linspace(ret_min, ret_max, n_points)
    points: list[FrontierPoint] = []

    for target in targets:
        constraints = [
            _budget_constraint(),
            {"type": "eq", "fun": lambda w, t=target: w @ mu - t},
        ]
        result = minimize(
            fun=_portfolio_variance,
            x0=w_min,  # warm-start from a known feasible, low-variance point
            args=(sigma,),
            method="SLSQP",
            bounds=_bounds(n, long_only),
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if not result.success:
            # A few targets near the very top can be infeasible to hit exactly
            # under long-only; skip them rather than emit a bogus point.
            continue
        w = _clean(result.x)
        vol = float(np.sqrt(_portfolio_variance(w, sigma)))
        exp_ret = float(w @ mu)
        sharpe = (exp_ret - risk_free) / vol if vol > 0 else 0.0
        points.append(FrontierPoint(w, exp_ret, vol, sharpe))

    return points


# --------------------------------------------------------------------------- #
# Risk parity (equal risk contribution)
# --------------------------------------------------------------------------- #
def risk_parity_weights(sigma: np.ndarray) -> np.ndarray:
    """The risk-parity portfolio: weights chosen so every asset contributes the
    SAME amount of risk to the total, rather than the same amount of capital.

    Motivation: in an equal-weight portfolio a volatile, correlated asset
    quietly dominates the risk even though it holds the same dollars. Risk
    parity fixes the risk budget instead of the capital budget, which tends to
    be far better diversified in risk terms. It uses only the covariance matrix,
    so like minimum-variance it needs no return forecast.

    The maths. The risk contribution of asset i is

        RC_i = w_i * (Sigma w)_i / sqrt(w' Sigma w)

    and these sum exactly to the total volatility (Euler's theorem for the
    homogeneous-degree-1 volatility function). We want all RC_i equal. We solve
    it by minimising the sum of squared pairwise differences of the contributions
    under sum(w) = 1 and w >= 0. At the optimum every contribution matches, which
    is exactly equal risk contribution.
    """
    n = sigma.shape[0]

    def objective(w: np.ndarray) -> float:
        portfolio_var = _portfolio_variance(w, sigma)
        if portfolio_var < 1e-18:
            return 1e6
        marginal = sigma @ w                      # (Sigma w)_i
        contrib = w * marginal                    # un-normalised risk contributions
        # Penalise dispersion: every contribution should equal the average.
        target = contrib.mean()
        return float(np.sum((contrib - target) ** 2))

    result = minimize(
        fun=objective,
        x0=_equal_weight_start(n),
        method="SLSQP",
        bounds=_bounds(n, long_only=True),  # risk parity is inherently long-only
        constraints=[_budget_constraint()],
        options={"ftol": 1e-14, "maxiter": 2000},
    )
    if not result.success:
        raise RuntimeError(f"risk-parity optimisation failed: {result.message}")
    return _clean(result.x)


# --------------------------------------------------------------------------- #
# Closed-form unconstrained solution (teaching)
# --------------------------------------------------------------------------- #
def unconstrained_tangency(
    mu: np.ndarray,
    sigma: np.ndarray,
    risk_free: float = 0.0,
) -> np.ndarray:
    """The closed-form maximum-Sharpe portfolio when the ONLY constraint is the
    budget (sum(w) = 1) and short selling is allowed.

    Dropping the inequality w >= 0 makes the problem solvable with pure linear
    algebra. Maximising the Sharpe ratio subject only to the budget gives

        w_unnormalised = Sigma^{-1} (mu - r_f)
        w = w_unnormalised / sum(w_unnormalised)

    This is worth knowing for three reasons: it is exact (no solver, no
    convergence to worry about), it is the canonical formula in every textbook,
    and contrasting it with the long-only SLSQP solution shows concretely what
    the no-shorting constraint costs. We invert with `np.linalg.solve` rather
    than forming Sigma^{-1} explicitly, which is both faster and numerically
    steadier.
    """
    excess = mu - risk_free
    raw = np.linalg.solve(sigma, excess)  # Sigma^{-1} (mu - r_f)
    total = raw.sum()
    if abs(total) < 1e-12:
        raise RuntimeError("degenerate tangency portfolio (weights sum to ~0)")
    return raw / total


def _clean(w: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Tidy a solver result: snap tiny negative weights (numerical dust from the
    long-only boundary) to zero and renormalise so the weights sum to exactly 1.
    This keeps downstream invariants (sum-to-one, non-negativity) exact rather
    than approximate."""
    w = np.where(np.abs(w) < tol, 0.0, w)
    s = w.sum()
    if s != 0:
        w = w / s
    return w
