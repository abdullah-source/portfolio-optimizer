"""The portfolios must obey their constraints exactly: fully invested
(weights sum to 1) and long-only (no negative weights). If these break, every
downstream number is meaningless, so these are the foundation tests."""

from __future__ import annotations

import numpy as np
import pytest

from portopt.optimize import (
    min_variance_weights,
    max_sharpe_weights,
    risk_parity_weights,
    efficient_frontier,
)


def _all_long_only_portfolios(mu, sigma):
    return {
        "min_variance": min_variance_weights(sigma),
        "max_sharpe": max_sharpe_weights(mu, sigma),
        "risk_parity": risk_parity_weights(sigma),
    }


@pytest.mark.parametrize("name", ["min_variance", "max_sharpe", "risk_parity"])
def test_weights_sum_to_one(name, mu, sigma):
    w = _all_long_only_portfolios(mu, sigma)[name]
    assert np.isclose(w.sum(), 1.0, atol=1e-8), f"{name} weights sum to {w.sum()}"


@pytest.mark.parametrize("name", ["min_variance", "max_sharpe", "risk_parity"])
def test_weights_long_only(name, mu, sigma):
    w = _all_long_only_portfolios(mu, sigma)[name]
    # Allow only floating-point dust below zero.
    assert (w >= -1e-8).all(), f"{name} has a negative weight: {w}"


def test_frontier_points_respect_constraints(mu, sigma):
    frontier = efficient_frontier(mu, sigma, n_points=15)
    assert len(frontier) > 0
    for pt in frontier:
        assert np.isclose(pt.weights.sum(), 1.0, atol=1e-6)
        assert (pt.weights >= -1e-7).all()
        assert pt.volatility > 0
