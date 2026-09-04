"""
End-to-end demo of the full pipeline on synthetic data:

  1. Simulate a small asset universe with a covariance matrix and market weights.
  2. Derive Pi via reverse optimization.
  3. Simulate two Polymarket-style probability series, one that genuinely
     Granger-causes an asset's returns, one that's pure noise.
  4. Run the causality screen (Eq. 2-3) -> only the genuine one survives.
  5. Estimate magnitude (Eq. 4) -> build Q and P.
  6. Calibrate Omega three ways (Eq. 5, 6, 7-8).
  7. Compute the BL posterior (Eq. 1) and compare to the prior.

Run with: python notebooks/synthetic_demo.py
"""
import numpy as np
import pandas as pd

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from black_litterman import (
    implied_equilibrium_returns,
    black_litterman_posterior,
    omega_v1_probability_scaled,
    omega_v2_logit_covariance,
    omega_v3_accuracy_scaled,
    test_causality,
    build_view,
    build_pick_matrix,
    build_view_vector,
)

np.random.seed(6)

# ---------------------------------------------------------------------------
# 1. Asset universe: 4 assets, synthetic covariance + market-cap weights
# ---------------------------------------------------------------------------
ASSETS = ["NVDA", "TSM", "XLK", "SPY"]
N = len(ASSETS)

vols = np.array([0.45, 0.35, 0.22, 0.16])  # annualized vol
corr = np.array([
    [1.00, 0.55, 0.60, 0.50],
    [0.55, 1.00, 0.50, 0.45],
    [0.60, 0.50, 1.00, 0.75],
    [0.50, 0.45, 0.75, 1.00],
])
sigma = np.outer(vols, vols) * corr

market_weights = np.array([0.30, 0.15, 0.25, 0.30])
risk_aversion = 2.5
tau = 0.05

pi = implied_equilibrium_returns(sigma, market_weights, risk_aversion)
print("Implied equilibrium returns (Pi):")
for a, r in zip(ASSETS, pi):
    print(f"  {a}: {r:+.4f}")

# ---------------------------------------------------------------------------
# 2. Simulate two Polymarket-style probability series (daily, 250 obs)
#    - "genuine": Granger-causes NVDA returns with a lag
#    - "noise": unrelated random walk in probability space
#
# NOTE on calibration: with daily-return-scale noise (~1-3% std) and the
# tiny day-to-day probability moves a real prediction market usually makes,
# the true relationship is very weak relative to noise, and a naive OLS/VAR
# coefficient recovered from ~250 observations is extremely unstable (you
# can get "significant" p-values with wildly overstated implied magnitudes
# just by chance — a classic weak-signal/winner's-curse problem). We use a
# lower return noise and a wider probability-swing scale here specifically
# so the recovered effect size stays plausible AND the causality test
# result is stable. A real deployment needs much more data, longer
# lag/window robustness checks, and probably shrinkage on the magnitude
# estimate — see "Not yet started" in the README.
# ---------------------------------------------------------------------------
T = 250
dates = pd.date_range("2025-01-01", periods=T, freq="B")

# NVDA-like daily returns
nvda_returns = np.random.normal(0.0003, 0.008, T)

# genuine market: probability shifts *lead* NVDA returns by 1 day
genuine_shock = np.random.normal(0, 0.06, T)
genuine_prob = np.clip(0.5 + np.cumsum(genuine_shock) * 0.25, 0.05, 0.95)
# inject the causal link: NVDA return at t responds to genuine_prob change at t-1
genuine_prob_change = np.diff(genuine_prob, prepend=genuine_prob[0])
for t in range(1, T):
    nvda_returns[t] += 0.04 * genuine_prob_change[t - 1]

# noise market: independent random walk, no link to returns
noise_shock = np.random.normal(0, 0.06, T)
noise_prob = np.clip(0.5 + np.cumsum(noise_shock) * 0.25, 0.05, 0.95)
noise_prob_change = np.diff(noise_prob, prepend=noise_prob[0])

returns_series = pd.Series(nvda_returns, index=dates, name="R")
genuine_dP = pd.Series(genuine_prob_change, index=dates, name="dP")
noise_dP = pd.Series(noise_prob_change, index=dates, name="dP")

# ---------------------------------------------------------------------------
# 3. Causality screen (Eq. 2-3)
# ---------------------------------------------------------------------------
print("\n--- Causality screen ---")
genuine_result = test_causality(returns_series, genuine_dP, lag_order=2)
print(f"Genuine market: forward p={genuine_result.forward_p_value:.4f}, "
      f"reverse p={genuine_result.reverse_p_value:.4f}, "
      f"usable_as_view={genuine_result.usable_as_view}")

noise_result = test_causality(returns_series, noise_dP, lag_order=2)
print(f"Noise market:   forward p={noise_result.forward_p_value:.4f}, "
      f"reverse p={noise_result.reverse_p_value:.4f}, "
      f"usable_as_view={noise_result.usable_as_view}")

# ---------------------------------------------------------------------------
# 4. Build the view (only the genuine market survives the screen)
# ---------------------------------------------------------------------------
current_prob = float(genuine_prob[-1])
view = build_view(
    event_id="nvda-export-controls-eased",
    assets={"NVDA": 1.0},
    causality_result=genuine_result,
    current_probability=current_prob,
)
assert view is not None, "Expected the genuine market to pass the causality screen"
print(f"\nBuilt view: {view}")

views = [view]
p_matrix = build_pick_matrix(views, ASSETS)
q_vector = build_view_vector(views)
p_market = np.array([v.current_probability for v in views])

print(f"\nPick matrix P:\n{p_matrix}")
print(f"View vector Q: {q_vector}")

# ---------------------------------------------------------------------------
# 5. Calibrate Omega three ways
# ---------------------------------------------------------------------------
omega_v1 = omega_v1_probability_scaled(sigma, p_matrix, tau, p_market)
print(f"\nOmega (v1, probability-scaled):\n{omega_v1}")

# For v2 we need a probability history panel; use the genuine market's
# own history as a single-column example (K=1 here).
prob_history = genuine_prob.reshape(-1, 1)
omega_v2 = omega_v2_logit_covariance(prob_history)
print(f"Omega (v2, logit-space covariance):\n{omega_v2}")

omega_v3 = omega_v3_accuracy_scaled(
    sigma, p_matrix, tau, p_market,
    time_to_event_days=np.array([30.0]),
    liquidity=np.array([250_000.0]),
)
print(f"Omega (v3, accuracy-scaled):\n{omega_v3}")

# ---------------------------------------------------------------------------
# 6. Black-Litterman posterior (using v1's Omega)
# ---------------------------------------------------------------------------
result = black_litterman_posterior(sigma, pi, p_matrix, q_vector, omega_v1, tau=tau)

print("\n--- Black-Litterman posterior (Omega v1) ---")
for a, prior_r, post_r in zip(ASSETS, pi, result.posterior_returns):
    shift = post_r - prior_r
    print(f"  {a}: prior={prior_r:+.4f}  posterior={post_r:+.4f}  shift={shift:+.4f}")
