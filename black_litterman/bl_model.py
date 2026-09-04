"""
Core Black-Litterman engine.

Implements the master formula:

    E[R] = [ (tau*Sigma)^-1 + P^T Omega^-1 P ]^-1 * [ (tau*Sigma)^-1 Pi + P^T Omega^-1 Q ]

as well as the reverse-optimization step used to derive the equilibrium
return vector Pi from market-cap weights (the standard Black-Litterman
prior), and the posterior covariance matrix.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class BLResult:
    posterior_returns: np.ndarray      # E[R], N x 1
    posterior_covariance: np.ndarray   # N x N
    implied_equilibrium_returns: np.ndarray  # Pi, N x 1


def implied_equilibrium_returns(
    sigma: np.ndarray,
    market_weights: np.ndarray,
    risk_aversion: float,
) -> np.ndarray:
    """
    Reverse-optimize the CAPM-consistent equilibrium return vector Pi.

    Pi = delta * Sigma * w_mkt

    Parameters
    ----------
    sigma : (N, N) covariance matrix
    market_weights : (N,) market-cap weights, should sum to 1
    risk_aversion : delta, the market's implied risk-aversion coefficient
    """
    sigma = np.asarray(sigma, dtype=float)
    w = np.asarray(market_weights, dtype=float).reshape(-1, 1)
    pi = risk_aversion * sigma @ w
    return pi.flatten()


def estimate_risk_aversion(
    expected_market_return: float,
    risk_free_rate: float,
    market_variance: float,
) -> float:
    """delta = (E[R_m] - R_f) / Var(R_m), the standard textbook estimator."""
    return (expected_market_return - risk_free_rate) / market_variance


def black_litterman_posterior(
    sigma: np.ndarray,
    pi: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    omega: np.ndarray,
    tau: float = 0.05,
) -> BLResult:
    """
    Compute the Black-Litterman posterior expected returns and covariance.

    Parameters
    ----------
    sigma : (N, N) historical covariance matrix
    pi    : (N,) implied equilibrium returns
    p     : (K, N) pick matrix mapping views to assets
    q     : (K,) view vector (expected returns/impacts per view)
    omega : (K, K) view uncertainty matrix (diagonal or full)
    tau   : scalar controlling confidence in the equilibrium prior

    Returns
    -------
    BLResult with posterior_returns (N,), posterior_covariance (N, N),
    and the implied_equilibrium_returns passed in (for convenience/logging).
    """
    sigma = np.asarray(sigma, dtype=float)
    pi = np.asarray(pi, dtype=float).reshape(-1, 1)
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float).reshape(-1, 1)
    omega = np.asarray(omega, dtype=float)

    n = sigma.shape[0]
    if pi.shape[0] != n:
        raise ValueError(f"pi has {pi.shape[0]} entries, expected {n} to match sigma")
    if p.shape[1] != n:
        raise ValueError(f"P has {p.shape[1]} columns, expected {n} to match sigma")
    k = p.shape[0]
    if q.shape[0] != k:
        raise ValueError(f"Q has {q.shape[0]} entries, expected {k} to match P's rows")
    if omega.shape != (k, k):
        raise ValueError(f"Omega has shape {omega.shape}, expected ({k}, {k})")

    tau_sigma_inv = np.linalg.inv(tau * sigma)

    # Guard against a singular Omega (e.g. a view with ~zero uncertainty).
    try:
        omega_inv = np.linalg.inv(omega)
    except np.linalg.LinAlgError:
        omega_inv = np.linalg.pinv(omega)

    middle = tau_sigma_inv + p.T @ omega_inv @ p
    middle_inv = np.linalg.inv(middle)

    rhs = tau_sigma_inv @ pi + p.T @ omega_inv @ q
    posterior_returns = middle_inv @ rhs

    # Posterior covariance of the returns themselves (not just the estimate
    # of the mean) adds back Sigma, per He & Litterman (1999):
    posterior_covariance = sigma + middle_inv

    return BLResult(
        posterior_returns=posterior_returns.flatten(),
        posterior_covariance=posterior_covariance,
        implied_equilibrium_returns=pi.flatten(),
    )


def mean_variance_weights(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    risk_aversion: float,
) -> np.ndarray:
    """
    Unconstrained optimal weights: w = (1/delta) * Sigma^-1 * E[R].
    Useful as a sanity-check / downstream step after computing the BL posterior.
    """
    sigma_inv = np.linalg.inv(covariance)
    mu = np.asarray(expected_returns, dtype=float).reshape(-1, 1)
    w = (1.0 / risk_aversion) * sigma_inv @ mu
    return w.flatten()
