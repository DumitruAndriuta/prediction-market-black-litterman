"""
LLM-based semantic mapping between Polymarket events and financial assets,
implementing the two discovery directions described in the paper:

  1. Portfolio-to-Event: given an asset universe, find Polymarket contracts
     that are significant drivers for those assets.
  2. Event-to-Asset: given a high-impact Polymarket event, find the
     First-Order (direct) and Second-Order (sector/thematic) assets it
     would move.

Uses the Anthropic Messages API with a strict "JSON only" system prompt,
per the structured-output pattern. Requires ANTHROPIC_API_KEY to be set
in the environment.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List

import anthropic

MODEL = "claude-sonnet-4-5"  # swap for whichever model you have access to


@dataclass
class EventAssetPair:
    event_question: str
    condition_id: str
    ticker: str
    order: str          # "first" or "second"
    rationale: str


_PORTFOLIO_TO_EVENT_SYSTEM = """You are a quantitative research assistant. You will be given a \
list of asset tickers and a list of active Polymarket prediction market questions. \
Identify which (market, ticker) pairs represent a case where a "Yes" resolution would be a \
structural break / significant idiosyncratic or systematic driver for that specific ticker.

Respond ONLY with a JSON array, no preamble, no markdown fences. Each element:
{"condition_id": str, "ticker": str, "order": "first"|"second", "rationale": str (<= 20 words)}
Only include pairs with a genuine, specific economic link. Omit weak or generic pairs.
"""

_EVENT_TO_ASSET_SYSTEM = """You are a quantitative research assistant. You will be given a \
Polymarket prediction market question and a universe of candidate tickers. \
Identify which tickers would be materially affected if this market resolves "Yes", \
classifying each as "first" order (direct exposure) or "second" order (sector/thematic \
spillover).

Respond ONLY with a JSON array, no preamble, no markdown fences. Each element:
{"ticker": str, "order": "first"|"second", "rationale": str (<= 20 words)}
Only include tickers with a genuine, specific economic link. Omit weak or generic links.
"""


def _client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY not set. Get one at https://console.anthropic.com and "
            "export it before calling the LLM mapper."
        )
    return anthropic.Anthropic(api_key=api_key)


def _call_json(system: str, user_content: str) -> list:
    client = _client()
    response = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        system=system,
        messages=[{"role": "user", "content": user_content}],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM did not return valid JSON. Raw output:\n{text}") from e


def discover_events_for_portfolio(
    tickers: List[str],
    markets: List["Market"],  # from polymarket_client.Market
) -> List[EventAssetPair]:
    """Portfolio-to-Event direction: for a fixed asset universe, find relevant markets."""
    market_lines = "\n".join(
        f"- condition_id={m.condition_id} | {m.question}" for m in markets
    )
    user_content = (
        f"Tickers: {', '.join(tickers)}\n\nActive markets:\n{market_lines}"
    )
    raw_pairs = _call_json(_PORTFOLIO_TO_EVENT_SYSTEM, user_content)

    question_by_id = {m.condition_id: m.question for m in markets}
    return [
        EventAssetPair(
            event_question=question_by_id.get(p["condition_id"], ""),
            condition_id=p["condition_id"],
            ticker=p["ticker"],
            order=p.get("order", "first"),
            rationale=p.get("rationale", ""),
        )
        for p in raw_pairs
    ]


def discover_assets_for_event(
    market: "Market",  # from polymarket_client.Market
    candidate_tickers: List[str],
) -> List[EventAssetPair]:
    """Event-to-Asset direction: for a single high-impact market, find relevant assets."""
    user_content = (
        f"Market question: {market.question}\n"
        f"Candidate tickers: {', '.join(candidate_tickers)}"
    )
    raw_pairs = _call_json(_EVENT_TO_ASSET_SYSTEM, user_content)

    return [
        EventAssetPair(
            event_question=market.question,
            condition_id=market.condition_id,
            ticker=p["ticker"],
            order=p.get("order", "first"),
            rationale=p.get("rationale", ""),
        )
        for p in raw_pairs
    ]
