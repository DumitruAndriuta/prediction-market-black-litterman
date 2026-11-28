# Prediction Market Black-Litterman: Backtest Results and Conclusions

## Summary

This document reports a backtest of a Black-Litterman portfolio model that takes its views from Polymarket probabilities. The test used Federal Reserve rate decision markets as the main case, and tariff, recession and government shutdown markets as further cases. The result is a controlled null. When the causality screen is corrected for testing six assets at once, it almost never produces a view. When it does, trading on the view does not beat an equal weight portfolio. Without the correction, the screen produces many spurious views and loses a large part of the performance of equal weight in every test. The data cover a short period, one narrow family of events and six ETFs, so the result does not refute the idea behind the model. It shows that this specification has no detectable edge in these samples.

## Data and design

**Data.** Trades come from the Polymarket dataset SII-WANGZJ/Polymarket\_data on Hugging Face, read directly with DuckDB. For each market I used the last trade price of each day as the YES probability. As a check, 95% of resolved Fed markets ended near 0 or 1, which confirms the price is on a YES basis. Asset prices for SPY, TLT, SHY, GLD, UUP and USO come from Yahoo Finance.

**Fed markets.** There are 87 markets across 22 meetings, each with up to four outcomes (cut 50 basis points or more, cut 25, hold, hike). I built two daily series for the next meeting: the expected rate change in basis points, and the probability of a cut. Days where the series jumps from one meeting to the next are dropped. The probability change is the series the package uses as the Polymarket input, so that its units match Equation 4.

**Event families.** Tariffs (33 markets, 18 November 2024 to 31 March 2026), government shutdown (27 markets) and recession (4 markets) were chosen by keyword, with market volume above 500,000 USD and a life of at least 30 days. Each family becomes one daily series, the volume weighted average of probability changes across the markets that traded that day. Oil, crypto and inflation were screened and not backtested. Oil has fewer trading days than the estimation window, the crypto markets are price barriers and the asset universe has no crypto asset, and the inflation keywords matched unrelated markets.

**Backtest.** Every five trading days the model looks back 200 trading days, tests whether the Polymarket series Granger causes each asset, builds views for the assets that pass, and runs Black-Litterman with equal weights as the market portfolio (risk aversion 2.5, tau 0.05). Weights are long only and fully invested, with a cost of 10 basis points per unit of turnover. The Polymarket series is lagged by one day, because trades after the US close are not known at the ETF close.

**Strategies.**

- BL\_orig: the original specification, 12 uncorrected Granger tests at p below 0.10, with views from a VAR forecast.
- BL\_holm: the same views, with a Holm correction across the six assets.
- BL\_pkg: the package pipeline, with the forward and reverse causality screen, Equation 4 magnitudes, Equation 5 uncertainty and a Holm correction.
- BL\_pkg\_literal: the same, with Q taken exactly as written in the paper. It gave identical results to BL\_pkg in every run.
- BL\_noviews: Black-Litterman with no views. Because the prior comes from equal weights, this equals equal weight.
- EqualWeight and SPY as benchmarks.

**Inference.** Sharpe differences use a paired stationary bootstrap with 5,000 resamples and a mean block of 10 days. A placebo test repeats each strategy with the Polymarket series circularly shifted by a random offset, which keeps its autocorrelation but breaks its link to returns. The main runs use 100 placebo draws.

## Results

### Federal Reserve markets

The test covers 29 May 2025 to 7 October 2026, which is 342 trading days after the estimation window and about 69 rebalances.

| Strategy | Ann. return | Ann. vol | Sharpe | Max drawdown | Avg turnover |
| --- | --- | --- | --- | --- | --- |
| BL\_orig | 3.6% | 13.0% | 0.34 | −14.2% | 0.79 |
| BL\_holm | 21.0% | 8.4% | 2.32 | −6.6% | 0.08 |
| BL\_pkg | 19.7% | 8.2% | 2.23 | −6.6% | 0.08 |
| BL\_noviews | 20.0% | 8.2% | 2.27 | −6.6% | 0.03 |
| EqualWeight | 20.0% | 8.2% | 2.27 | −6.6% | 0.03 |
| SPY | 23.9% | 12.0% | 1.84 | −8.9% | 0.01 |

BL\_orig made 1.13 views per rebalance. BL\_holm and BL\_pkg each made 0.03 views per rebalance, which is about two views in the whole sample, and held equal weight in 97% of rebalances. The correlation between the one day lagged probability change and next day returns is small for every asset (between −0.027 and 0.016), except USO at −0.085, which is about two standard errors and one of six tests.

### Tariff markets

The tariff series ends on 31 March 2026, so the test covers 11 September 2025 to 31 March 2026, which is 139 trading days and about 28 rebalances. It is a small test.

| Strategy | Ann. return | Ann. vol | Sharpe | Max drawdown | Avg turnover |
| --- | --- | --- | --- | --- | --- |
| BL\_orig | 5.7% | 12.6% | 0.51 | −9.2% | 1.23 |
| BL\_holm | 25.0% | 9.7% | 2.36 | −3.8% | 0.38 |
| BL\_pkg | 30.5% | 9.2% | 2.93 | −3.8% | 0.17 |
| BL\_noviews | 32.0% | 9.1% | 3.10 | −3.8% | 0.05 |
| EqualWeight | 32.0% | 9.1% | 3.10 | −3.8% | 0.05 |
| SPY | −0.7% | 12.9% | 0.01 | −8.9% | 0.04 |

BL\_orig made 1.46 views per rebalance. BL\_holm made 0.46 views per rebalance, with no views in 75% of rebalances. BL\_pkg made 0.04 views per rebalance, with no views in 96% of rebalances. The Sharpe ratios of 2 to 3 reflect this short window and should not be read as achievable performance.

### Sharpe differences against equal weight

| Test | Strategy | Sharpe difference | 95% CI | p value |
| --- | --- | --- | --- | --- |
| Fed | BL\_orig | −1.93 | \[−3.38, −0.58\] | 0.01 |
| Fed | BL\_holm | +0.05 | \[−0.10, +0.22\] | 0.55 |
| Fed | BL\_pkg | −0.04 | \[−0.29, +0.17\] | 0.80 |
| Tariffs | BL\_orig | −2.59 | \[−4.34, −0.10\] | 0.02 |
| Tariffs | BL\_holm | −0.74 | \[−1.66, −0.03\] | 0.07 |
| Tariffs | BL\_pkg | −0.17 | \[−0.61, +0.04\] | 0.48 |

For tariff BL\_holm the confidence interval just excludes zero while the p value is 0.07. The two are computed differently, so I describe this result as borderline.

### Placebo tests

| Test | Strategy | Real Sharpe | Placebo median | Placebo 5th to 95th percentile | Real Sharpe percentile | Placebo views per rebalance | Real views per rebalance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fed | BL\_holm | 2.32 | 2.24 | 1.05 to 2.33 | 94% | 0.15 | 0.03 |
| Fed | BL\_pkg | 2.23 | 2.26 | 1.13 to 2.47 | 46% | 0.12 | 0.03 |
| Tariffs | BL\_holm | 2.36 | 3.10 | 0.95 to 3.10 | 21% | 0.12 | 0.46 |
| Tariffs | BL\_pkg | 2.93 | 3.10 | 1.08 to 3.10 | 23% | 0.10 | 0.04 |

Two points matter when reading this table. First, the Fed BL\_holm percentile of 94% does not indicate a signal. The real strategy made almost no views and so stayed in equal weight, while the placebo draws that did make views fell below it. Second, a placebo median of 3.10 for tariffs equals the equal weight Sharpe, because most placebo draws made no views at all.

In the Fed sample the real series produced fewer views than the shifted copies (0.03 against 0.12 to 0.15). In the tariff sample BL\_holm produced about four times as many views as the placebo copies (0.46 against 0.12), which suggests some in sample link between tariff probabilities and returns. Trading on those views did not help, since the real Sharpe sits at the 21st percentile of the placebo distribution. Estimation windows overlap by 195 of 200 days, so these views probably come from one or two episodes and not from many independent findings.

### Cost of noisy views

The placebo draws measure what spurious views cost. The average placebo Sharpe is below equal weight by 0.24 (BL\_holm) and 0.27 (BL\_pkg) in the Fed sample, and by 0.40 and 0.30 in the tariff sample. The uncorrected screen is far worse. BL\_orig underperformed equal weight in every test, with Sharpe differences of −1.93 (Fed), −2.59 (tariffs), −1.43 (recession) and −1.95 (shutdown), all significant at the 5% level. Its turnover was 0.8 to 1.2 per rebalance, against 0.03 to 0.05 for equal weight. In the Fed sample, that turnover costs about 4 percentage points a year at 10 basis points, which explains part of the 16 point gap in annual return. The rest comes from the views themselves. These tests share the same six ETFs and overlapping dates, so they are not independent confirmations.

### Timing sensitivity

Removing the one day lag on the Fed series raises the correlation between probability changes and next day returns to 0.13 for SPY and 0.10 for TLT. This includes information from Polymarket trades after the US close, so I treat it as leakage. With this specification the screen made 0.64 views per rebalance for BL\_holm and BL\_pkg, against 0.15 to 0.18 for the placebo copies (20 placebo draws). Neither strategy beat equal weight.

| Strategy | Sharpe | Difference against equal weight (95% CI) | p value |
| --- | --- | --- | --- |
| BL\_orig | 0.90 | −1.42 \[−3.04, +0.21\] | 0.08 |
| BL\_holm | 2.00 | −0.31 \[−1.83, +1.02\] | 0.68 |
| BL\_pkg | 1.35 | −0.97 \[−2.66, +0.69\] | 0.27 |
| EqualWeight | 2.31 | n/a | n/a |

The uncorrected screen is the one case here that is not significant at 5% (p = 0.08), although the point estimate points the same way.

### Recession and shutdown markets

These two families were run once with 500 bootstrap resamples and no placebo, so I treat them as exploratory.

- Recession (27 May 2025 to 5 October 2026): BL\_holm and BL\_pkg made no views at all and were identical to equal weight (Sharpe 2.35). BL\_orig had a Sharpe of 0.92 (difference −1.43, p = 0.04). SPY had a correlation of −0.128 with the lagged probability change. That is an in sample figure from one of about 18 correlations examined across families and assets, and the rolling screen never acted on it, so I report it as an observation and not as a finding.
- Shutdown (25 June 2025 to 1 April 2026): BL\_pkg made no views and BL\_holm made 0.05 per rebalance. BL\_holm had a Sharpe of 2.59 against 3.11 for equal weight (difference −0.53, p = 0.40). BL\_orig had a Sharpe of 1.17 (difference −1.95, p = 0.02). The activity is concentrated in the autumn 2025 shutdown, so there is little to learn from this series.

## Interpretation

The results fit one story. The Fed rate path is priced quickly in bond and equity markets, and fed funds futures carry the same information at much higher liquidity. A daily Polymarket series therefore has little to add, and the corrected screen reflects that by staying silent. The tariff series is the only case where the corrected screen finds something, and that finding does not survive out of sample. The most robust result is the one about the screen itself: testing several assets without a correction creates views that carry no information and cost a lot of performance, and the Holm correction removes most of that damage.

The package's reverse causality screen appears to matter. In the tariff sample BL\_holm made views in 25% of rebalances, while BL\_pkg, which also requires that reverse causality is rejected, did so in only 4%. I have not yet separated how much of this gap comes from the reverse screen and how much from the different test.

## Limitations

**Sample size.** The Fed test has about 342 out of sample days and about 69 rebalances, and the tariff test has about 139 days and about 28 rebalances. Sharpe differences of the usual size between allocation rules cannot be distinguished from zero at this length. Treat the results as a feasibility test.

**Multiple testing and overlapping windows.** Each rebalance tests six assets, and consecutive 200 day windows overlap by 195 days, so one spurious relationship can persist across many rebalances. The Holm correction reduces this, but selection from a short window remains fragile. The lag order is fixed at 2 and is not re selected for each window. Across families and assets I looked at many correlations and several tests, and I did not correct for that.

**Narrow event coverage.** The test uses Fed, tariff, recession and shutdown markets and six liquid ETFs. The shutdown and tariff series are concentrated in a few episodes. The paper's full pipeline, with LLM discovery of event and asset pairs across a wide universe, is not exercised.

**Look ahead in LLM mapping.** An LLM that maps events to assets in a historical test knows how the events resolved. Mappings produced this way cannot be treated as ex ante. This backtest used a hand specified asset universe, so the LLM stage is untested.

**Timing.** Polymarket trades continuously, while daily prices are cut at one UTC time that falls after the US equity close. The one day lag may discard some real next day information, and removing it uses a few hours of post close information. Weekend moves are attributed to the next trading day.

**Data quality.** Daily prices are last trade prices, which can bounce and go stale in thin markets. In the event series, prices within 2% of 0 or 1 are ignored to avoid resolution jumps. The family level probability is a volume weighted average across different markets and is not the probability of a single event. Fed outcomes are coded as +25 basis points for any hike and −50 for any large cut.

**Departures from the paper.** The Fed test uses the change in the probability of a cut as the Polymarket input to keep the units of Equation 4 consistent. Equation 4 ignores feedback inside the VAR. Views driven by one event are treated as independent in a diagonal uncertainty matrix. Only the probability scaled uncertainty (version 1) was evaluated. Version 2 needs a unit conversion and version 3 collapses to a diagonal matrix as implemented. Under Equation 5, views on unlikely events are heavily discounted.

**Portfolio construction.** The optimiser is long only with a fixed risk aversion and a linear cost. An equal weight portfolio stands in for the market portfolio, so the equilibrium returns are not consistent with CAPM in the sense the model intends. None of tau, risk aversion, rebalance frequency or view horizon was tuned.

**Absolute returns.** All strategies earned high Sharpe ratios in these windows, including equal weight at 2.27 and 3.10. This reflects the sample period and should not be quoted as expected performance.

## Conclusion

Across the Fed, tariff, recession and shutdown markets, the Polymarket views did not improve on an equal weight portfolio. With a multiple testing correction, the screen rarely fires and the portfolio stays in equal weight. Without it, the screen produces spurious views that cost between 1.4 and 2.6 points of Sharpe ratio. The placebo test shows that a similar loss appears when the Polymarket series carries no real information, which is evidence that the screen can select noise.

This is a documented null result at daily frequency for a narrow set of events. It does not show that prediction market probabilities are useless as views. It shows that for rate sensitive assets and a few political events, with daily data and short samples, this specification finds no edge, and that the multiple testing correction is necessary for the method to be safe.

## Suggested next steps

- Run one pre specified test with weekly returns, report it either way and do not tune it.
- Separate how much of the gap between BL\_holm and BL\_pkg comes from the reverse causality screen, by counting which condition rejects each view.
- Test event families with more independent episodes, and assets with a closer link to the event, such as crypto assets for crypto markets.
- Freeze the event and asset mapping before the sample, or use an LLM with a cutoff earlier than the sample start, before testing the discovery stage.
- Implement the unit conversion for uncertainty version 2 and evaluate it, or state that only version 1 was tested.
