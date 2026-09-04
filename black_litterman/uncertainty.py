"""
Uncertainty matrix (Omega) calibration.

Implements the three specifications discussed in the paper:

  v1 - Baseline, probability-scaled diagonal (Eq. 5, after Wu & Sun 2025)
  v2 - Logit-space covariance, non-diagonal (Eq. 6, after Deng, Zhou & Cao 2025)
  v3 - Forecasting-accuracy-scaled diagonal, adjusting for time-to-event and
       liquidity (Eq. 7-8)
"""
from __future__ import annotations

import numpy as np


def _pick_view_variance(sigma: np.ndarray, p: np.ndarray) -> np.ndarray:
    """
    Returns the diagonal of P * tau*Sigma * P^T, i.e. the prior variance
    implied for each view by the pick matrix and covariance structure.
    Note: pass tau*sigma in if you want the tau-scaled version used in Eq. 5/8.
    """
    view_cov = p @ sigma @ p.T
    return np.diag(view_cov)


def omega_v1_probability_scaled(
    sigma: np.ndarray,
    p: np.ndarray,
    tau: float,
    p_market: np.ndarray,
    eps: float = 1e-4,
) -> np.ndarray:
    """
    Eq. 5:  omega_kk = (P * tau*Sigma * P^T)_kk / p_PM,k

    As market consensus (p_PM) approaches 1, uncertainty shrinks and the
    view gets more posterior weight.

    Parameters
    ----------
    p_market : (K,) array of "Yes" outcome probabilities in (0, 1)
    eps : floor to avoid division by zero when p_market -> 0
    """
    p_market = np.clip(np.asarray(p_market, dtype=float), eps, 1.0)
    view_var = _pick_view_variance(tau * np.asarray(sigma, dtype=float), np.asarray(p, dtype=float))
    diag = view_var / p_market
    return np.diag(diag)


def omega_v2_logit_covariance(
    prob_history: np.ndarray,
) -> np.ndarray:
    """
    Eq. 6: Omega = Cov(delta(logit(p_i)), delta(logit(p_j)))

    Maps bounded Polymarket probability series into logit space, takes
    first differences, and returns their sample covariance matrix. This
    naturally produces a non-diagonal Omega (correlated views).

    Parameters
    ----------
    prob_history : (T, K) array — T timesteps of probabilities for K
        markets/views, each in (0, 1).

    Returns
    -------
    (K, K) covariance matrix in logit-difference space.
    """
    prob_history = np.asarray(prob_history, dtype=float)
    eps = 1e-6
    clipped = np.clip(prob_history, eps, 1 - eps)
    logit = np.log(clipped / (1 - clipped))
    delta_logit = np.diff(logit, axis=0)  # (T-1, K)

    if delta_logit.shape[0] < 2:
        raise ValueError(
            "Need at least 3 timesteps of probability history to estimate a covariance matrix"
        )

    return np.cov(delta_logit, rowvar=False)


def omega_v3_accuracy_scaled(
    sigma: np.ndarray,
    p: np.ndarray,
    tau: float,
    p_market: np.ndarray,
    time_to_event_days: np.ndarray,
    liquidity: np.ndarray,
    time_decay_rate: float = 0.01,
    liquidity_ref: float = 100_000.0,
    eps: float = 1e-4,
) -> np.ndarray:
    """
    Eq. 7-8: Omega = D * Sigma_PM * D^T,  where D = diag(z_1, ..., z_K)

        z_kk = (P * tau*Sigma * P^T)_kk / (s_k * p_PM,k)
        s_k  = f(time_to_event) * g(liquidity)

    Here Sigma_PM is taken as the diagonal view-variance matrix itself
    (i.e. this collapses to a diagonal Omega scaled by a forecasting
    accuracy multiplier s_k); if you want the full non-diagonal version,
    combine this with omega_v2's logit covariance as Sigma_PM.

    f(time_to_event): exponential decay — further from resolution means
        the signal is discounted (uncertainty grows as time_to_event grows).
        f = exp(-time_decay_rate * time_to_event_days)
    g(liquidity): liquidity ratio relative to a reference liquidity level,
        capped at 1 (thin markets are only ever penalized, not rewarded
        beyond the reference level).
        g = min(liquidity / liquidity_ref, 1.0)

    Parameters
    ----------
    time_to_event_days : (K,) days remaining until each market resolves
    liquidity : (K,) a liquidity proxy per market, e.g. open interest or
        24h volume in USD
    """
    p_market = np.clip(np.asarray(p_market, dtype=float), eps, 1.0)
    time_to_event_days = np.asarray(time_to_event_days, dtype=float)
    liquidity = np.asarray(liquidity, dtype=float)

    f = np.exp(-time_decay_rate * time_to_event_days)  # in (0, 1], ->1 near resolution
    g = np.minimum(liquidity / liquidity_ref, 1.0)      # in (0, 1]
    s = f * g
    s = np.clip(s, eps, 1.0)  # avoid blow-up as f,g -> 0

    view_var = _pick_view_variance(tau * np.asarray(sigma, dtype=float), np.asarray(p, dtype=float))
    z = view_var / (s * p_market)
    return np.diag(z)
