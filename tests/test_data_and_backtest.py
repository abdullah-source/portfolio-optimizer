"""Tests for the data generator, moment estimation, and the backtest harness."""

from __future__ import annotations

import numpy as np

from portopt.data import generate_returns, estimate_moments, TRADING_DAYS
from portopt.optimize import min_variance_weights, max_sharpe_weights
from portopt.risk import backtest


def test_generator_is_deterministic():
    a = generate_returns(seed=7)
    b = generate_returns(seed=7)
    assert a.equals(b), "same seed must give identical data"


def test_generator_shape_and_columns():
    df = generate_returns(n_assets=5, n_obs=300, seed=1)
    assert df.shape == (300, 5)
    assert list(df.columns) == [f"A{i}" for i in range(5)]


def test_covariance_is_symmetric_psd(sigma):
    """A covariance matrix must be symmetric and positive semi-definite, or the
    optimisation problem is not even well posed."""
    assert np.allclose(sigma, sigma.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(sigma)
    assert (eigvals > -1e-10).all(), f"covariance not PSD: min eig {eigvals.min()}"


def test_moments_have_correlation_structure(sigma):
    """The synthetic data should produce genuine off-diagonal correlation,
    otherwise diversification would be trivial and the project pointless."""
    d = np.sqrt(np.diag(sigma))
    corr = sigma / np.outer(d, d)
    off_diag = corr[~np.eye(len(corr), dtype=bool)]
    assert off_diag.mean() > 0.1, "expected meaningful positive correlation"


def test_annualisation_scales_as_expected():
    df = generate_returns(seed=3)
    mu_d, sig_d = estimate_moments(df, annualize=False)
    mu_a, sig_a = estimate_moments(df, annualize=True)
    assert np.allclose(mu_a, mu_d * TRADING_DAYS)
    assert np.allclose(sig_a, sig_d * TRADING_DAYS)


def test_backtest_adds_equal_weight_and_reports(returns, mu, sigma):
    w_mv = min_variance_weights(sigma)
    w_ms = max_sharpe_weights(mu, sigma)
    result = backtest(returns, {"MinVariance": w_mv, "MaxSharpe": w_ms})
    # Equal-weight is injected automatically.
    assert "EqualWeight" in result.metrics.index
    assert set(["ann_return", "ann_volatility", "sharpe", "max_drawdown"]).issubset(
        result.metrics.columns
    )
    # Growth curves start near 1 (after the first day's return).
    assert result.cumulative_returns.shape[1] == 3


def test_backtest_min_variance_lowest_realized_vol(returns, mu, sigma):
    """In-sample, the minimum-variance weights should give the lowest realised
    volatility of the three optimised portfolios plus equal-weight."""
    from portopt.optimize import risk_parity_weights

    w_mv = min_variance_weights(sigma)
    w_ms = max_sharpe_weights(mu, sigma)
    w_rp = risk_parity_weights(sigma)
    result = backtest(
        returns, {"MinVariance": w_mv, "MaxSharpe": w_ms, "RiskParity": w_rp}
    )
    vols = result.metrics["ann_volatility"]
    assert vols["MinVariance"] == vols.min()
