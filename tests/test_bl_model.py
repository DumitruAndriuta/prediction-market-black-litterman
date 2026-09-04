import numpy as np
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from black_litterman.bl_model import (
    implied_equilibrium_returns,
    black_litterman_posterior,
    estimate_risk_aversion,
)
from black_litterman.uncertainty import (
    omega_v1_probability_scaled,
    omega_v2_logit_covariance,
    omega_v3_accuracy_scaled,
)
from black_litterman.magnitude import estimate_magnitude, build_view, build_pick_matrix, build_view_vector
from black_litterman.causality import CausalityResult


SIGMA = np.array([
    [0.04, 0.01, 0.00],
    [0.01, 0.03, 0.01],
    [0.00, 0.01, 0.02],
])
WEIGHTS = np.array([0.5, 0.3, 0.2])


def test_implied_equilibrium_returns_shape_and_sign():
    pi = implied_equilibrium_returns(SIGMA, WEIGHTS, risk_aversion=2.0)
    assert pi.shape == (3,)
    # positive market weights + positive-definite sigma => positive equilibrium returns
    assert np.all(pi > 0)


def test_estimate_risk_aversion():
    delta = estimate_risk_aversion(expected_market_return=0.08, risk_free_rate=0.02, market_variance=0.04)
    assert delta == pytest.approx(1.5)


def test_bl_posterior_with_no_views_equals_pi_direction():
    """With a single, totally uninformative (huge-variance) view, the posterior should
    stay very close to the equilibrium prior Pi."""
    pi = implied_equilibrium_returns(SIGMA, WEIGHTS, risk_aversion=2.0)
    p = np.array([[1.0, 0.0, 0.0]])
    q = np.array([10.0])  # a wild, uninformative view...
    omega = np.array([[1e8]])  # ...but with near-infinite uncertainty
    result = black_litterman_posterior(SIGMA, pi, p, q, omega, tau=0.05)
    np.testing.assert_allclose(result.posterior_returns, pi, atol=1e-3)


def test_bl_posterior_shape():
    pi = implied_equilibrium_returns(SIGMA, WEIGHTS, risk_aversion=2.0)
    p = np.array([[1.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    q = np.array([0.02, 0.01])
    omega = np.diag([0.001, 0.002])
    result = black_litterman_posterior(SIGMA, pi, p, q, omega, tau=0.05)
    assert result.posterior_returns.shape == (3,)
    assert result.posterior_covariance.shape == (3, 3)


def test_bl_posterior_dimension_mismatch_raises():
    pi = np.array([0.1, 0.2, 0.3])
    p = np.array([[1.0, 0.0]])  # wrong number of columns
    q = np.array([0.05])
    omega = np.array([[0.001]])
    with pytest.raises(ValueError):
        black_litterman_posterior(SIGMA, pi, p, q, omega, tau=0.05)


def test_omega_v1_shrinks_with_higher_probability():
    p = np.array([[1.0, 0.0, 0.0]])
    low_conf = omega_v1_probability_scaled(SIGMA, p, tau=0.05, p_market=np.array([0.1]))
    high_conf = omega_v1_probability_scaled(SIGMA, p, tau=0.05, p_market=np.array([0.9]))
    assert high_conf[0, 0] < low_conf[0, 0]


def test_omega_v2_logit_covariance_shape():
    rng = np.random.default_rng(0)
    prob_history = np.clip(0.5 + np.cumsum(rng.normal(0, 0.01, (50, 2)), axis=0), 0.05, 0.95)
    omega = omega_v2_logit_covariance(prob_history)
    assert omega.shape == (2, 2)
    # covariance matrices are symmetric
    np.testing.assert_allclose(omega, omega.T)


def test_omega_v2_requires_enough_history():
    with pytest.raises(ValueError):
        omega_v2_logit_covariance(np.array([[0.5], [0.51]]))


def test_omega_v3_penalizes_far_and_illiquid_markets():
    p = np.array([[1.0, 0.0, 0.0]])
    near_liquid = omega_v3_accuracy_scaled(
        SIGMA, p, tau=0.05, p_market=np.array([0.6]),
        time_to_event_days=np.array([1.0]), liquidity=np.array([1_000_000.0]),
    )
    far_illiquid = omega_v3_accuracy_scaled(
        SIGMA, p, tau=0.05, p_market=np.array([0.6]),
        time_to_event_days=np.array([180.0]), liquidity=np.array([500.0]),
    )
    assert far_illiquid[0, 0] > near_liquid[0, 0]


def test_estimate_magnitude():
    causality_result = CausalityResult(
        lag_order=2,
        forward_causal=True,
        forward_p_value=0.01,
        reverse_causal=False,
        reverse_p_value=0.8,
        psi1_coefficients=np.array([0.3, 0.1]),
    )
    q_k = estimate_magnitude(causality_result, current_probability=0.7)
    assert q_k == pytest.approx(0.4 * 0.3)


def test_build_view_rejects_failed_causality_screen():
    failed = CausalityResult(
        lag_order=2, forward_causal=False, forward_p_value=0.5,
        reverse_causal=False, reverse_p_value=0.5,
        psi1_coefficients=np.array([0.1, 0.1]),
    )
    view = build_view("evt", {"NVDA": 1.0}, failed, current_probability=0.5)
    assert view is None


def test_build_view_rejects_reverse_causality():
    reverse_only = CausalityResult(
        lag_order=2, forward_causal=True, forward_p_value=0.01,
        reverse_causal=True, reverse_p_value=0.01,
        psi1_coefficients=np.array([0.1, 0.1]),
    )
    view = build_view("evt", {"NVDA": 1.0}, reverse_only, current_probability=0.5)
    assert view is None


def test_pick_matrix_and_view_vector_alignment():
    passed = CausalityResult(
        lag_order=1, forward_causal=True, forward_p_value=0.01,
        reverse_causal=False, reverse_p_value=0.9,
        psi1_coefficients=np.array([0.2]),
    )
    v1 = build_view("evt1", {"NVDA": 1.0}, passed, current_probability=0.4)
    v2 = build_view("evt2", {"XLK": 1.0, "SPY": -1.0}, passed, current_probability=0.6)
    universe = ["NVDA", "TSM", "XLK", "SPY"]
    p = build_pick_matrix([v1, v2], universe)
    q = build_view_vector([v1, v2])

    np.testing.assert_array_equal(p, np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -1.0],
    ]))
    assert q.shape == (2,)


def test_pick_matrix_unknown_asset_raises():
    passed = CausalityResult(
        lag_order=1, forward_causal=True, forward_p_value=0.01,
        reverse_causal=False, reverse_p_value=0.9,
        psi1_coefficients=np.array([0.2]),
    )
    v1 = build_view("evt1", {"UNKNOWN_TICKER": 1.0}, passed, current_probability=0.4)
    with pytest.raises(KeyError):
        build_pick_matrix([v1], ["NVDA", "TSM"])
