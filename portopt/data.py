"""Where the numbers come from: synthetic returns and moment estimation.

Two jobs live here.

1. `generate_returns` builds a deterministic matrix of daily asset returns so
   the whole library runs offline and the tests are reproducible. The data is
   not random noise: assets share common "factor" exposures, so the resulting
   covariance matrix has real correlation structure (the thing diversification
   actually exploits). Without correlation structure, every portfolio question
   becomes trivial, so a realistic generator matters.

2. `estimate_moments` turns a returns matrix into the two inputs every
   mean-variance method needs: the expected-return vector mu and the covariance
   matrix Sigma. We annualise both, because Sharpe ratios and "expected return"
   are quoted per year by convention.

A note on convention: returns are SIMPLE returns (r_t = P_t / P_{t-1} - 1),
arranged as a (T observations) x (N assets) matrix. Rows are time, columns are
assets. This is the orientation pandas and numpy covariance functions expect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Trading days in a year. Daily returns are annualised by scaling the mean by
# this and the covariance by this (variance scales linearly with time under the
# usual i.i.d. assumption, so volatility scales with the square root).
TRADING_DAYS = 252


def generate_returns(
    n_assets: int = 6,
    n_obs: int = 1000,
    n_factors: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic synthetic daily-returns matrix with real
    correlation structure.

    Model (a simple linear factor model, which is how real return covariance is
    usually understood):

        r_i = alpha_i + sum_k beta_{i,k} * f_k + epsilon_i

    where f_k are a few common factors every asset loads on (think "the market"
    and "a sector tilt"), and epsilon_i is asset-specific idiosyncratic noise.
    Shared factor exposure is exactly what makes assets correlated, so this
    produces a covariance matrix with the off-diagonal structure that makes
    diversification meaningful.

    Each asset also gets a small persistent drift (alpha_i) so expected returns
    differ across assets. If every asset had the same mean, the maximum-Sharpe
    and minimum-variance portfolios would collapse together and there would be
    nothing interesting to optimise.

    Returns a DataFrame of shape (n_obs, n_assets) with columns A0, A1, ...
    """
    rng = np.random.default_rng(seed)

    # Daily factor returns: modest volatility, mean near zero.
    factor_vol = 0.010  # ~1% daily factor moves
    factors = rng.normal(0.0, factor_vol, size=(n_obs, n_factors))

    # Each asset's loading on each factor. Drawn once, then fixed. Loadings
    # spread around 1 so assets co-move but not identically.
    betas = rng.normal(1.0, 0.4, size=(n_assets, n_factors))

    # Idiosyncratic daily volatility, different per asset, plus the systematic
    # part. Idiosyncratic risk is what diversification can wash out; factor risk
    # is not (every asset shares it), which is the lesson the covariance encodes.
    idio_vol = rng.uniform(0.008, 0.020, size=n_assets)
    idio = rng.normal(0.0, 1.0, size=(n_obs, n_assets)) * idio_vol

    # Per-asset daily drift so expected returns genuinely differ AND are clearly
    # positive. Real assets carry a positive risk premium; the drift must also
    # dominate the sampling noise in the (mean-zero) factor returns, otherwise an
    # estimated expected return can come out negative and a max-Sharpe ("tangency")
    # portfolio stops being well defined. Annual drifts land roughly 10%-25%.
    alpha = rng.uniform(0.00040, 0.00100, size=n_assets)

    # Pin the in-sample mean of the noise to zero by demeaning each column. The
    # factor and idiosyncratic terms exist to create realistic covariance, not to
    # move expected returns; left alone, their sampling noise (~10%+ annualized
    # here) swamps the drift and an estimated expected return can come out
    # negative. Demeaning makes expected return equal alpha exactly, so the
    # covariance structure is preserved but the risk premium is clean and
    # positive. Estimation error in mu is explored deliberately elsewhere.
    factors = factors - factors.mean(axis=0)
    idio = idio - idio.mean(axis=0)

    # r = alpha + factor exposure + idiosyncratic noise.
    systematic = factors @ betas.T  # (n_obs, n_assets)
    returns = alpha + systematic + idio

    cols = [f"A{i}" for i in range(n_assets)]
    return pd.DataFrame(returns, columns=cols)


def estimate_moments(
    returns: pd.DataFrame,
    annualize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the expected-return vector and covariance matrix from a returns
    matrix.

    Expected returns: the sample mean of each column. This is the single
    weakest input in all of mean-variance optimisation (see the explainer on
    estimation error) but it is the standard estimate and the right baseline.

    Covariance: the sample covariance matrix. We use pandas' `.cov()`, which
    uses the unbiased (ddof=1) estimator. Covariance is far more stable to
    estimate than the mean, which is part of why minimum-variance and risk
    parity (covariance-only methods) tend to behave better out of sample than
    methods that lean hard on expected returns.

    Annualisation: multiply mean by TRADING_DAYS and covariance by TRADING_DAYS.
    Variance scales linearly with the horizon under i.i.d. returns, so a daily
    covariance becomes annual by multiplying by the number of periods.

    Returns (mu, Sigma) as numpy arrays of shape (N,) and (N, N).
    """
    mu = returns.mean().to_numpy()
    sigma = returns.cov().to_numpy()

    if annualize:
        mu = mu * TRADING_DAYS
        sigma = sigma * TRADING_DAYS

    # Symmetrise to kill tiny floating-point asymmetries. A covariance matrix is
    # symmetric by definition; numerical drift can break that and upset solvers.
    sigma = 0.5 * (sigma + sigma.T)
    return mu, sigma
