"""
Thin client for Polymarket's public Gamma API (market metadata, prices,
and historical probability series).

NOTE: this sandbox environment cannot reach gamma-api.polymarket.com to
test connectivity, so treat this module as a well-structured starting
point rather than verified-working code. Polymarket's API has changed
shape before — check https://docs.polymarket.com before relying on it,
and adjust field names in `_parse_market` / `_parse_price_history` if the
response schema has drifted.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional

import requests

GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
CLOB_BASE_URL = "https://clob.polymarket.com"


@dataclass
class Market:
    condition_id: str
    question: str
    slug: str
    end_date: Optional[datetime]
    yes_probability: float          # current "Yes" price, treated as p_PM
    volume_usd: float
    liquidity_usd: float
    active: bool
    closed: bool

    @property
    def days_to_resolution(self) -> Optional[float]:
        if self.end_date is None:
            return None
        delta = self.end_date - datetime.now(timezone.utc)
        return max(delta.total_seconds() / 86400.0, 0.0)


class PolymarketClient:
    def __init__(self, session: Optional[requests.Session] = None, timeout: float = 10.0):
        self.session = session or requests.Session()
        self.timeout = timeout

    def search_markets(self, query: str, limit: int = 25, active_only: bool = True) -> List[Market]:
        """
        Search for markets matching a free-text query (e.g. an asset name
        or a topic). Used for the 'Portfolio-to-Event' discovery direction,
        typically after an LLM has proposed candidate search terms.
        """
        params = {"limit": limit}
        if active_only:
            params["active"] = "true"
            params["closed"] = "false"
        # The Gamma API supports a `search`/`_q` style param on some
        # endpoints; verify current param name in the docs before shipping.
        params["search"] = query

        resp = self.session.get(f"{GAMMA_BASE_URL}/markets", params=params, timeout=self.timeout)
        resp.raise_for_status()
        return [self._parse_market(m) for m in resp.json()]

    def get_high_liquidity_markets(self, min_liquidity_usd: float = 50_000, limit: int = 50) -> List[Market]:
        """
        Pull currently active markets above a liquidity floor. Used for the
        'Event-to-Asset' discovery direction, where we start from
        high-impact events and ask an LLM which assets they affect.
        """
        params = {"active": "true", "closed": "false", "limit": limit, "order": "liquidity", "ascending": "false"}
        resp = self.session.get(f"{GAMMA_BASE_URL}/markets", params=params, timeout=self.timeout)
        resp.raise_for_status()
        markets = [self._parse_market(m) for m in resp.json()]
        return [m for m in markets if m.liquidity_usd >= min_liquidity_usd]

    def get_price_history(self, condition_id: str, interval: str = "1d") -> "pd.DataFrame":  # noqa: F821
        """
        Pull historical Yes-price (probability) series for a market, for
        use in the logit-covariance Omega calibration (Eq. 6) and the
        Granger causality tests (Eq. 2-3).

        Returns a DataFrame with columns ['timestamp', 'probability'].
        """
        import pandas as pd  # local import to keep top-level deps light

        params = {"market": condition_id, "interval": interval}
        resp = self.session.get(f"{CLOB_BASE_URL}/prices-history", params=params, timeout=self.timeout)
        resp.raise_for_status()
        raw = resp.json().get("history", [])
        df = pd.DataFrame(raw)
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["t"], unit="s", utc=True)
            df["probability"] = df["p"].astype(float)
            df = df[["timestamp", "probability"]]
        return df

    @staticmethod
    def _parse_market(raw: dict) -> Market:
        end_date = None
        if raw.get("endDate"):
            try:
                end_date = datetime.fromisoformat(raw["endDate"].replace("Z", "+00:00"))
            except ValueError:
                end_date = None

        # outcomePrices is typically a JSON-encoded list like '["0.63", "0.37"]'
        # for a binary [Yes, No] market; adjust parsing if a market has >2 outcomes.
        yes_prob = 0.5
        prices = raw.get("outcomePrices")
        if prices:
            import json
            try:
                parsed = json.loads(prices) if isinstance(prices, str) else prices
                yes_prob = float(parsed[0])
            except (ValueError, IndexError, TypeError, __import__("json").JSONDecodeError):
                pass

        return Market(
            condition_id=raw.get("conditionId", raw.get("id", "")),
            question=raw.get("question", ""),
            slug=raw.get("slug", ""),
            end_date=end_date,
            yes_probability=yes_prob,
            volume_usd=float(raw.get("volume", 0) or 0),
            liquidity_usd=float(raw.get("liquidity", 0) or 0),
            active=bool(raw.get("active", False)),
            closed=bool(raw.get("closed", False)),
        )
