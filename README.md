# Multi-Asset Portfolio Allocation Using Prediction Market-Implied Probabilities

A prototype implementation of a Black-Litterman framework where the **View
Vector (Q)** and **Uncertainty Matrix (Ω)** are derived from Polymarket
prediction-market probabilities instead of subjective analyst inputs, using
an LLM to semantically map events to affected assets.

This is a research prototype, not a production trading system. See
[Status](#status) below for exactly what's implemented, tested, and stubbed.

**Headline result:** backtested on Polymarket Fed rate decision and tariff
markets, the method found no edge over an equal weight portfolio. With a
multiple testing correction, the causality screen almost never produces a
view. Without the correction, it produces spurious views that lose between
1.4 and 2.6 Sharpe points against equal weight. See [Results](#results).

📄 Full writeup: [docs/prediction-market-bl.pdf](docs/prediction-market-bl.pdf)
and the backtest results in [docs/RESULTS.md](docs/RESULTS.md)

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
| Historical data: Fed markets | — | `build_fed.py` |
| Historical data: event families | — | `build_events.py` |
| Rolling window backtest, placebo and bootstrap | — | `backtest.py` |

## Results

The backtest uses the public Hugging Face dataset
[SII-WANGZJ/Polymarket_data](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data)
instead of the live API. It runs a 200 trading day estimation window,
rebalances every 5 trading days, holds long only weights across SPY, TLT,
SHY, GLD, UUP and USO, and charges 10 bps per unit of turnover. The
Polymarket series is lagged by one day.

| Test | Window | Equal weight Sharpe | BL_holm | BL_pkg | BL_orig (no correction) |
|---|---|---|---|---|---|
| Fed rate decisions | 29 May 2025 to 7 Oct 2026 (342 days) | 2.27 | 2.32 | 2.23 | 0.34 |
| Tariffs | 11 Sep 2025 to 31 Mar 2026 (139 days) | 3.10 | 2.36 | 2.93 | 0.51 |

Views per rebalance: Fed 0.03 (BL_holm and BL_pkg) against 1.13 (BL_orig);
tariffs 0.46 (BL_holm), 0.04 (BL_pkg) and 1.46 (BL_orig).

- **BL_orig** tests each asset without correction. **BL_holm** uses the same
  views with a Holm correction across assets. **BL_pkg** uses the package
  pipeline in this repo (forward and reverse causality screen, Eq. 4 and
  Eq. 5, Holm correction).
- **No evidence of an edge.** The corrected strategies stay in equal weight
  in 75% to 97% of rebalances. Their Sharpe differences against equal
  weight are small and not significant, except tariff BL_holm, which
  lost 0.74 (p = 0.07).
- **Uncorrected views are costly.** BL_orig underperformed equal weight in
  every test (Fed, tariffs, recession, shutdown), significant at 5% in each.
  A placebo test, where the Polymarket series is circularly shifted,
  shows that noise alone produces similar losses.
- **Recession and shutdown markets** were run once as exploratory tests
  and made almost no views.
- Sharpe levels reflect these short windows. Do not read them as
  achievable performance.

Raw outputs are in `results/`. File names encode the run, for example
`fed_s1_p100` means the Fed test, timing shift 1, 100 placebo draws.

## Status

**Implemented, tested, and runnable on synthetic data:**
- Black-Litterman engine (equilibrium returns, posterior mean & covariance)
- Bivariate VAR + Granger causality screen (forward and reverse)
- Magnitude estimation and View/Pick-matrix construction
- All three Ω calibration methods
- `notebooks/synthetic_demo.py` runs the full pipeline end-to-end on
  simulated data and `tests/` covers the core math (`pytest tests/` — 14
  passing tests)

**Run on real historical data:**
- Data pipeline and rolling window backtest with transaction costs,
  Holm correction, stationary bootstrap and placebo test, on Fed rate
  decision and tariff markets (full runs), and recession and shutdown
  markets (exploratory runs). The backtest scripts have no unit tests.
- Only Ω v1 was evaluated in the backtest. Ω v2 needs a unit conversion
  before use, and Ω v3 collapses to a diagonal matrix as implemented.

**Stubbed / unverified — structured but not tested against live data:**
- `polymarket_client.py` — written against Polymarket's public Gamma/CLOB
  API shape as documented, but not exercised against the live API in this
  environment. Field names may have drifted; check
  [docs.polymarket.com](https://docs.polymarket.com) before relying on it.
- `llm_mapper.py` — the two discovery-direction prompts are written and
  parse-tested against mock JSON, but not run against a live model + real
  market list end-to-end. Requires `ANTHROPIC_API_KEY`. The backtest used
  a hand specified asset universe, so the LLM discovery stage is untested.

**Not yet started:**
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

## Reproducing the backtest

Run everything from the repository root. You need a free Hugging Face
account and a read token, because anonymous access gets rate limited.

```bash
hf auth login
hf download SII-WANGZJ/Polymarket_data markets.parquet --repo-type dataset --local-dir .

python build_fed.py                          # Fed markets: fed_markets.csv, fed_daily.parquet
python build_events.py                       # event families: event_<family>.csv
python backtest.py                           # Fed test
python backtest.py --fx event_tariffs.csv    # tariff test
```

Useful options: `--shift 0` (remove the one day lag, which includes a few
hours of post close information), `--placebos 0 --boot 500` (quick run),
`--synthetic` (smoke test with no data files). Trade data is read lazily
from Hugging Face with DuckDB, so the 21 GB trades file is not downloaded.
Asset prices come from Yahoo Finance. Raw data files are not stored in
this repository.

## Limitations

The samples are short (139 to 342 test days), cover one narrow set of
events and six ETFs, and the estimation windows overlap heavily, so a
single spurious relationship can persist across many rebalances. The
Fed rate path is also priced quickly elsewhere, which makes it a hard
test. The LLM mapping stage is untested, and a historical test of it
would have look ahead bias. The full list is in
[docs/RESULTS.md](docs/RESULTS.md).

## References

Wolfers & Zitzewitz (2004, 2006); Idzorek (2002); He & Litterman (1999);
Abolghasemi & Dimitrov (2020); Wu & Sun (2025); Deng, Zhou & Cao (2025);
Buehlmaier & Whited (2018); Hassan et al. (2019); Pankratz (2021);
Lopez-Lira & Tang (2023) — as cited in the accompanying write-up.
