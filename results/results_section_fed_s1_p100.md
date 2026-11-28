## Results

The backtest covers 2025-05-29 to 2026-10-07 (342 trading days after the 200-day estimation window), rebalancing every 5 trading days with a 10 bps cost per unit of turnover. All strategies are long-only and fully invested across SPY, TLT, SHY, GLD, UUP, USO.

| Strategy | Ann. return | Ann. vol | Sharpe | Max drawdown | Avg turnover |
|---|---|---|---|---|---|
| BL_orig | 3.6% | 13.0% | 0.34 | -14.2% | 0.79 |
| BL_holm | 21.0% | 8.4% | 2.32 | -6.6% | 0.08 |
| BL_pkg | 19.7% | 8.2% | 2.23 | -6.6% | 0.08 |
| BL_pkg_literal | 19.7% | 8.2% | 2.23 | -6.6% | 0.08 |
| BL_noviews | 20.0% | 8.2% | 2.27 | -6.6% | 0.03 |
| EqualWeight | 20.0% | 8.2% | 2.27 | -6.6% | 0.03 |
| SPY | 23.9% | 12.0% | 1.84 | -8.9% | 0.01 |

**View activity.** BL_orig: 1.13 views per rebalance, none in 29% of rebalances; BL_holm: 0.03 views per rebalance, none in 97% of rebalances; BL_pkg: 0.03 views per rebalance, none in 97% of rebalances; BL_pkg_literal: 0.03 views per rebalance, none in 97% of rebalances.

**Inference.** Paired stationary-bootstrap (5000 resamples, mean block 10 days) Sharpe differences:

| Comparison | Sharpe diff | 95% CI | p-value |
|---|---|---|---|
| BL_orig vs EqualWeight | -1.93 | [-3.38, -0.58] | 0.01 |
| BL_holm vs EqualWeight | +0.05 | [-0.10, +0.22] | 0.55 |
| BL_pkg vs EqualWeight | -0.04 | [-0.29, +0.17] | 0.80 |
| BL_pkg_literal vs EqualWeight | -0.04 | [-0.29, +0.18] | 0.80 |
| BL_holm vs BL_noviews | +0.05 | [-0.10, +0.23] | 0.57 |
| BL_pkg vs BL_noviews | -0.04 | [-0.29, +0.17] | 0.80 |

Differences significant at 5%: BL_orig vs EqualWeight. Treat with caution given the short sample and the number of comparisons.

**Placebo test.** Re-running the strategies 100 times with the Polymarket series circularly shifted by a random offset (which keeps its autocorrelation but breaks its link to returns):

| Strategy | Real Sharpe | Placebo median | Placebo 5th-95th pct | Real-Sharpe percentile | Placebo views / rebalance | Real views / rebalance |
|---|---|---|---|---|---|---|
| BL_holm | 2.32 | 2.24 | 1.05 to 2.33 | 94% | 0.15 | 0.03 |
| BL_pkg | 2.23 | 2.26 | 1.13 to 2.47 | 46% | 0.12 | 0.03 |

If the real Sharpe sits inside the placebo range, or real view counts are similar to placebo view counts, the screen is selecting noise rather than signal.
