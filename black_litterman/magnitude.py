"""
Magnitude estimation: turns confirmed-causal Polymarket events into the
View Vector Q (Eq. 4).

    q_k = ( sum_j psi1_j ) * (1.0 - P_k)

where sum_j psi1_j is the total expected price impact per 1-unit move in
the Polymarket-implied probability, and (1 - P_k) is the portion of the
event not yet priced in.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np

from .causality import CausalityResult


@dataclass
class View:
    """A single Black-Litterman view derived from one Polymarket event."""
    event_id: str
    assets: dict            # {ticker: weight}, e.g. {"NVDA": 1.0} or {"XLK": 1.0, "XLE": -1.0}
    current_probability: float   # P_k, current "Yes" price/probability
    magnitude: float             # q_k, from estimate_magnitude()


def estimate_magnitude(causality_result: CausalityResult, current_probability: float) -> float:
    """
    Eq. 4: q_k = (sum_j psi1_j) * (1 - P_k)

    Only call this once forward causality has been confirmed
    (causality_result.forward_causal is True) — see build_view() below,
    which enforces that.
    """
    total_psi = float(np.sum(causality_result.psi1_coefficients))
    return total_psi * (1.0 - current_probability)


def build_view(
    event_id: str,
    assets: dict,
    causality_result: CausalityResult,
    current_probability: float,
) -> View | None:
    """
    Construct a View from a causality test result, applying the paper's
    filtering rule: only markets with confirmed forward causality and no
    reverse causality are usable as views (see CausalityResult.usable_as_view).

    Returns None (and the caller should skip the event) if the market
    fails the causality screen.
    """
    if not causality_result.usable_as_view:
        return None
    q_k = estimate_magnitude(causality_result, current_probability)
    return View(
        event_id=event_id,
        assets=assets,
        current_probability=current_probability,
        magnitude=q_k,
    )


def build_pick_matrix(views: Iterable[View], asset_universe: List[str]) -> np.ndarray:
    """
    Constructs the K x N Pick Matrix P from a list of Views over a fixed
    asset universe (column order = asset_universe order).

    Each view's `assets` dict maps ticker -> weight (1 for long, -1 for
    short, arbitrary weights for spread/relative views).
    """
    views = list(views)
    index = {ticker: i for i, ticker in enumerate(asset_universe)}
    p = np.zeros((len(views), len(asset_universe)))
    for row, view in enumerate(views):
        for ticker, weight in view.assets.items():
            if ticker not in index:
                raise KeyError(f"Asset '{ticker}' in view '{view.event_id}' not in asset_universe")
            p[row, index[ticker]] = weight
    return p


def build_view_vector(views: Iterable[View]) -> np.ndarray:
    """Constructs the K x 1 View Vector Q from a list of Views, in the same order as build_pick_matrix."""
    return np.array([v.magnitude for v in views])
