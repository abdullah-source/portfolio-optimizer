"""The optimisers must actually optimise the thing they claim to.

These are the tests that prove the math is right rather than merely that the
code runs: minimum-variance really is the lowest-variance fully invested
portfolio, max-Sharpe really has the best Sharpe on the frontier, and risk
parity really equalises the per-asset risk contributions."""

from __future__ import annotations

import numpy as np

from portopt.optimize import (
    min_variance_weights,
    max_sharpe_weights,
    risk_parity_weights,
    efficient_frontier,
    unconstrained_tangency,
)
from portopt.risk import (
    portfolio_volatility,
    sharpe_ratio,
    risk_contributions,
)


def test_min_variance_beats_equal_weight(sigma, equal_weight):
    """The whole claim of the minimum-variance portfolio: lower variance than
    the naive equal-weight portfolio. If not, the optimiser is broken."""
    w_mv = min_variance_weights(sigma)
    vol_mv = portfolio_volatility(w_mv, sigma)
    vol_eq = portfolio_volatility(equal_weight, sigma)
    assert vol_mv < vol_eq, f"min-var vol {vol_mv} not below equal-weight {vol_eq}"


def test_min_variance_is_lowest_among_random_portfolios(sigma):
    """Stronger check: min-variance should beat a large sample of random
    long-only portfolios. A Monte Carlo sanity net for 'global minimum'."""
    rng = np.random.default_rng(0)
    n = sigma.shape[0]
    w_mv = min_variance_weights(sigma)
    vol_mv = portfolio_volatility(w_mv, sigma)
    for _ in range(2000):
        w = rng.random(n)
        w /= w.sum()
        assert portfolio_volatility(w, sigma) >= vol_mv - 1e-9


def test_max_sharpe_has_best_sharpe_on_frontier(mu, sigma):
    """The tangency portfolio must have a Sharpe at least as high as every
    point the frontier scan produces."""
    w_ms = max_sharpe_weights(mu, sigma)
    sharpe_ms = sharpe_ratio(w_ms, mu, sigma)
    frontier = efficient_frontier(mu, sigma, n_points=30)
    best_on_frontier = max(pt.sharpe for pt in frontier)
    # The dedicated max-Sharpe solve should match or beat the discretised scan.
    assert sharpe_ms >= best_on_frontier - 1e-6


def test_max_sharpe_beats_equal_weight(mu, sigma, equal_weight):
    w_ms = max_sharpe_weights(mu, sigma)
    assert sharpe_ratio(w_ms, mu, sigma) > sharpe_ratio(equal_weight, mu, sigma)


def test_risk_parity_equalizes_risk_contributions(sigma):
    """Every asset's risk contribution should be (nearly) equal. We measure the
    spread relative to the mean contribution and require it to be tiny."""
    w_rp = risk_parity_weights(sigma)
    rc = risk_contributions(w_rp, sigma)
    assert (rc > 0).all(), "risk contributions should all be positive"
    rel_spread = (rc.max() - rc.min()) / rc.mean()
    assert rel_spread < 1e-3, f"risk contributions not equal, spread={rel_spread}"


def test_risk_contributions_sum_to_volatility(sigma, equal_weight):
    """Euler's theorem: the per-asset risk contributions must sum exactly to the
    portfolio volatility, for ANY portfolio (here equal-weight)."""
    rc = risk_contributions(equal_weight, sigma)
    assert np.isclose(rc.sum(), portfolio_volatility(equal_weight, sigma), atol=1e-10)


def test_unconstrained_tangency_sharpe_at_least_long_only(mu, sigma):
    """Relaxing the no-shorting constraint can only help (or tie) the achievable
    Sharpe. The closed-form unconstrained tangency should not be worse than the
    long-only solution."""
    w_uc = unconstrained_tangency(mu, sigma)
    w_lo = max_sharpe_weights(mu, sigma)
    assert np.isclose(w_uc.sum(), 1.0, atol=1e-8)
    assert sharpe_ratio(w_uc, mu, sigma) >= sharpe_ratio(w_lo, mu, sigma) - 1e-6
