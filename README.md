# Multi-Asset Portfolio Allocation Using Prediction Market-Implied Probabilities

A prototype implementation of a Black-Litterman framework where the **View
Vector (Q)** and **Uncertainty Matrix (Ω)** are derived from Polymarket
prediction-market probabilities instead of subjective analyst inputs, using
an LLM to semantically map events to affected assets.

This is a research prototype, not a production trading system. See
[Status](#status) below for exactly what's implemented, tested, and stubbed.

📄 Full writeup: [docs/prediction-market-bl.pdf](docs/prediction-market-bl.pdf)

## Motivation

Standard Black-Litterman requires two hard-to-source inputs: a view on
expected returns (Q) and a confidence level for that view (Ω). This project
replaces both with objective, market-derived signals:

- **Q** is estimated from the historical relationship between an asset's
  returns and changes in a Polymarket contract's probability, via a
  Granger-causality-screened VAR and a magnitude-of-impact calculation.
- **Ω** is calibrated from the market's own probability dynamics (three
  alternative specifications are implemented — see below).

## Method → code map

| Paper section | Equation | Module |
|---|---|---|
| BL master formula | Eq. 1 | `black_litterman/bl_model.py` |
| Implied equilibrium returns (Π) | — | `black_litterman/bl_model.py::implied_equilibrium_returns` |
| Directional / reverse causality (VAR) | Eq. 2–3 | `black_litterman/causality.py` |
| Magnitude estimation (Q) | Eq. 4 | `black_litterman/magnitude.py` |
| Ω v1 — probability-scaled | Eq. 5 | `black_litterman/uncertainty.py::omega_v1_probability_scaled` |
| Ω v2 — logit-space covariance | Eq. 6 | `black_litterman/uncertainty.py::omega_v2_logit_covariance` |
| Ω v3 — accuracy-scaled | Eq. 7–8 | `black_litterman/uncertainty.py::omega_v3_accuracy_scaled` |
| Event/asset discovery (LLM) | — | `black_litterman/llm_mapper.py` |
| Polymarket data access | — | `black_litterman/polymarket_client.py` |

## Status

**Implemented, tested, and runnable on synthetic data:**
- Black-Litterman engine (equilibrium returns, posterior mean & covariance)
- Bivariate VAR + Granger causality screen (forward and reverse)
- Magnitude estimation and View/Pick-matrix construction
- All three Ω calibration methods
- `notebooks/synthetic_demo.py` runs the full pipeline end-to-end on
  simulated data and `tests/` covers the core math (`pytest tests/` — 14
  passing tests)

**Stubbed / unverified — structured but not tested against live data:**
- `polymarket_client.py` — written against Polymarket's public Gamma/CLOB
  API shape as documented, but not exercised against the live API in this
  environment. Field names may have drifted; check
  [docs.polymarket.com](https://docs.polymarket.com) before relying on it.
- `llm_mapper.py` — the two discovery-direction prompts are written and
  parse-tested against mock JSON, but not run against a live model + real
  market list end-to-end. Requires `ANTHROPIC_API_KEY`.

**Not yet started:**
- Backtesting harness (rolling-window causality re-estimation, transaction
  costs, portfolio rebalancing logic)
- Multi-outcome (non-binary) market support
- Idzorek-style confidence blending as a fallback when no causal market exists

## Quickstart

```bash
pip install -r requirements.txt
python notebooks/synthetic_demo.py   # full pipeline on synthetic data
pytest tests/                        # unit tests
```

To use the live data path, set `ANTHROPIC_API_KEY` and wire
`polymarket_client.PolymarketClient` + `llm_mapper` into a script similar to
`synthetic_demo.py`, substituting real market/price data for the simulated
series.

## References

Wolfers & Zitzewitz (2004, 2006); Idzorek (2002); He & Litterman (1999);
Abolghasemi & Dimitrov (2020); Wu & Sun (2025); Deng, Zhou & Cao (2025);
Buehlmaier & Whited (2018); Hassan et al. (2019); Pankratz (2021);
Lopez-Lira & Tang (2023) — as cited in the accompanying write-up.
