"""Shared fixtures: one deterministic returns matrix and its moments, reused
across the test modules so every test optimises against the same known data."""

from __future__ import annotations

import numpy as np
import pytest

from portopt.data import generate_returns, estimate_moments


@pytest.fixture(scope="session")
def returns():
    return generate_returns(n_assets=6, n_obs=1000, seed=42)


@pytest.fixture(scope="session")
def moments(returns):
    mu, sigma = estimate_moments(returns)
    return mu, sigma


@pytest.fixture(scope="session")
def mu(moments):
    return moments[0]


@pytest.fixture(scope="session")
def sigma(moments):
    return moments[1]


@pytest.fixture(scope="session")
def n_assets(returns):
    return returns.shape[1]


@pytest.fixture(scope="session")
def equal_weight(n_assets):
    return np.full(n_assets, 1.0 / n_assets)
