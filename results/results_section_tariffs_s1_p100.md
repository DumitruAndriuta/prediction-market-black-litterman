## Results

The backtest covers 2025-09-11 to 2026-03-31 (139 trading days after the 200-day estimation window), rebalancing every 5 trading days with a 10 bps cost per unit of turnover. All strategies are long-only and fully invested across SPY, TLT, SHY, GLD, UUP, USO.

| Strategy | Ann. return | Ann. vol | Sharpe | Max drawdown | Avg turnover |
|---|---|---|---|---|---|
| BL_orig | 5.7% | 12.6% | 0.51 | -9.2% | 1.23 |
| BL_holm | 25.0% | 9.7% | 2.36 | -3.8% | 0.38 |
| BL_pkg | 30.5% | 9.2% | 2.93 | -3.8% | 0.17 |
| BL_pkg_literal | 30.5% | 9.2% | 2.93 | -3.8% | 0.17 |
| BL_noviews | 32.0% | 9.1% | 3.10 | -3.8% | 0.05 |
| EqualWeight | 32.0% | 9.1% | 3.10 | -3.8% | 0.05 |
| SPY | -0.7% | 12.9% | 0.01 | -8.9% | 0.04 |

**View activity.** BL_orig: 1.46 views per rebalance, none in 4% of rebalances; BL_holm: 0.46 views per rebalance, none in 75% of rebalances; BL_pkg: 0.04 views per rebalance, none in 96% of rebalances; BL_pkg_literal: 0.04 views per rebalance, none in 96% of rebalances.

**Inference.** Paired stationary-bootstrap (5000 resamples, mean block 10 days) Sharpe differences:

| Comparison | Sharpe diff | 95% CI | p-value |
|---|---|---|---|
| BL_orig vs EqualWeight | -2.59 | [-4.34, -0.10] | 0.02 |
| BL_holm vs EqualWeight | -0.74 | [-1.66, -0.03] | 0.07 |
| BL_pkg vs EqualWeight | -0.17 | [-0.61, +0.04] | 0.48 |
| BL_pkg_literal vs EqualWeight | -0.17 | [-0.60, +0.04] | 0.47 |
| BL_holm vs BL_noviews | -0.74 | [-1.66, -0.04] | 0.07 |
| BL_pkg vs BL_noviews | -0.17 | [-0.61, +0.04] | 0.47 |

Differences significant at 5%: BL_orig vs EqualWeight. Treat with caution given the short sample and the number of comparisons.

**Placebo test.** Re-running the strategies 100 times with the Polymarket series circularly shifted by a random offset (which keeps its autocorrelation but breaks its link to returns):

| Strategy | Real Sharpe | Placebo median | Placebo 5th-95th pct | Real-Sharpe percentile | Placebo views / rebalance | Real views / rebalance |
|---|---|---|---|---|---|---|
| BL_holm | 2.36 | 3.10 | 0.95 to 3.10 | 21% | 0.12 | 0.46 |
| BL_pkg | 2.93 | 3.10 | 1.08 to 3.10 | 23% | 0.10 | 0.04 |

If the real Sharpe sits inside the placebo range, or real view counts are similar to placebo view counts, the screen is selecting noise rather than signal.
