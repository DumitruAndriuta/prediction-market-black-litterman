"""
Directional causality testing between an asset's returns and a Polymarket
probability series, following the dual-stage framework of Abolghasemi &
Dimitrov (2020) referenced in the paper.

Implements the bivariate VAR(p) system (Eq. 2-3):

    R_i,t    = a1 + sum_j phi1_j R_i,t-j    + sum_j psi1_j dP_k,t-j + eps1_t
    dP_k,t   = a2 + sum_j phi2_j R_i,t-j    + sum_j psi2_j dP_k,t-j + eps2_t

and reports:
  - whether Polymarket -> Asset Granger-causality holds (psi1_j jointly significant)
  - whether Asset -> Polymarket reverse-causality holds (phi2_j jointly significant),
    which would invalidate using that event as a view
  - the fitted psi1_j coefficients, needed downstream for magnitude estimation (Eq. 4)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests


@dataclass
class CausalityResult:
    lag_order: int
    forward_causal: bool          # Polymarket -> Asset
    forward_p_value: float
    reverse_causal: bool          # Asset -> Polymarket (bad if True)
    reverse_p_value: float
    psi1_coefficients: np.ndarray  # coefficients on dP_k,t-j in the returns equation
    usable_as_view: bool = field(init=False)

    def __post_init__(self):
        # A clean view requires forward causality without reverse causality.
        self.usable_as_view = self.forward_causal and not self.reverse_causal


def select_lag_order(
    returns: pd.Series,
    prob_changes: pd.Series,
    max_lag: int = 10,
    criterion: str = "aic",
) -> int:
    """Fit a VAR over a grid of lags and pick the order minimizing `criterion`."""
    df = pd.concat([returns, prob_changes], axis=1).dropna()
    df.columns = ["R", "dP"]
    model = VAR(df)
    max_lag = min(max_lag, len(df) // 3)  # keep enough dof
    max_lag = max(max_lag, 1)
    selection = model.select_order(max_lag)
    order = getattr(selection, criterion)
    return max(order, 1)


def test_causality(
    returns: pd.Series,
    prob_changes: pd.Series,
    lag_order: Optional[int] = None,
    alpha: float = 0.05,
) -> CausalityResult:
    """
    Fit the bivariate VAR(p) of Eq. 2-3 and test both directions of
    Granger causality.

    Parameters
    ----------
    returns : asset return series R_i,t (indexed by time, aligned with prob_changes)
    prob_changes : Polymarket probability change series dP_k,t (same index)
    lag_order : if None, selected automatically via AIC
    alpha : significance level for the joint F-test
    """
    df = pd.concat([returns, prob_changes], axis=1).dropna()
    df.columns = ["R", "dP"]

    if lag_order is None:
        lag_order = select_lag_order(returns, prob_changes)

    model = VAR(df)
    fitted = model.fit(lag_order)

    # Forward: does dP Granger-cause R?  (psi1_j jointly significant)
    forward_test = fitted.test_causality(caused="R", causing="dP", kind="f")
    # Reverse: does R Granger-cause dP?  (phi2_j jointly significant)
    reverse_test = fitted.test_causality(caused="dP", causing="R", kind="f")

    # Pull out the psi1_j coefficients (effect of lagged dP on R) from the
    # fitted VAR's equation for R.
    # fitted.params is a DataFrame indexed by ['const', 'L1.R', 'L1.dP', 'L2.R', ...]
    psi1 = np.array([
        fitted.params.loc[f"L{lag}.dP", "R"]
        for lag in range(1, lag_order + 1)
    ])

    return CausalityResult(
        lag_order=lag_order,
        forward_causal=bool(forward_test.pvalue < alpha),
        forward_p_value=float(forward_test.pvalue),
        reverse_causal=bool(reverse_test.pvalue < alpha),
        reverse_p_value=float(reverse_test.pvalue),
        psi1_coefficients=psi1,
    )


def test_causality_simple(
    returns: pd.Series,
    prob_changes: pd.Series,
    max_lag: int = 5,
) -> pd.DataFrame:
    """
    Thin wrapper around statsmodels' grangercausalitytests for a quick
    look at p-values across several lag orders (dP -> R direction only).
    Returns a DataFrame of lag -> p-value for the ssr F-test.
    """
    df = pd.concat([returns, prob_changes], axis=1).dropna()
    df.columns = ["R", "dP"]
    results = grangercausalitytests(df[["R", "dP"]], maxlag=max_lag, verbose=False)
    rows = []
    for lag, res in results.items():
        f_test = res[0]["ssr_ftest"]
        rows.append({"lag": lag, "f_stat": f_test[0], "p_value": f_test[1]})
    return pd.DataFrame(rows).set_index("lag")
