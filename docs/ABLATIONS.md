# Design ablations

These experiments fixed the engine's defaults during development. Each compares design choices on the same frozen model. Choices are judged on several independent simulated markets (different generator seeds), not only on the seed-42 market used in the headline report. Picking a setting from one run's test window would amount to fitting to the test set.

Reproduce any row with `PipelineConfig(...)` overrides. For example, `run_pipeline(market, replace(PipelineConfig(), mondrian="tier"))`.

## 1. Calibration groups: liquidity tier vs liquidity tier × rating band

The question was whether conditioning the conformal calibration on rating band as well as liquidity tier fixes the BBB under-coverage seen with tier-only groups. Cells with fewer than 40 calibration trades fall back to their tier, then to the pooled scores.

| Seed | Groups | 90% overall | BBB at 90% | AAA–AA at 90% | Interval score 90% | Interval score 95% |
|---|---|---|---|---|---|---|
| 42 | tier | 0.900 | 0.780 | 0.945 | 472 | 752 |
| 42 | tier × rating | 0.895 | 0.865 | 0.899 | **399** | **611** |
| 1 | tier | 0.894 | 0.789 | 0.936 | 462 | 751 |
| 1 | tier × rating | 0.889 | 0.876 | 0.894 | **419** | **665** |
| 2 | tier | 0.896 | 0.815 | 0.926 | 455 | 726 |
| 2 | tier × rating | 0.893 | 0.870 | 0.900 | **408** | **627** |
| 3 | tier | 0.904 | 0.824 | 0.946 | 449 | 723 |
| 3 | tier × rating | 0.894 | 0.877 | 0.898 | **433** | **659** |

**Decision: tier × rating (the default).** It improves on every seed:
- BBB coverage rises by 5–9 points.
- AAA–AA stops over-covering.
- The interval score (width plus a miss penalty; lower is better) falls on every seed at both levels.

The cost is about 0.5 point of marginal coverage, well inside the Wilson range. BBB remains the weakest subgroup, and the report says so.

## 2. Online calibration layer

All variants share the same model and calibration set. The seed-42 figures are reproduced in every run's report (Section 9) and in `metrics.json → diagnostics.online_method_benchmark`.

| Method | 90% coverage | 95% coverage | Unbounded intervals at 95% |
|---|---|---|---|
| Static split CQR | 0.81 | 0.86 | 0% |
| ACI γ = 0.005 | 0.87 | 0.93 | 10% |
| ACI γ = 0.02 | 0.90 | 0.95 | 26% |
| Quantile tracking, lr = 2 (default) | 0.90 | 0.94 | 0% |

**Decision: quantile tracking.** ACI reaches nominal coverage only by publishing infinite intervals, which a valuation desk cannot use. The learning rate lr = 2 balances coverage under stress against width. lr = 4 buys about 1 point at 95% for about 25% more width.

The tracker steps once per tier per **day** on the batch miss rate. An earlier per-trade version made the step size scale with trading volume: at 10× volume, intervals inflated about 9×.

## 3. Bad-print filter

The tolerance multiplier `hist_mult` and the per-rating-band systemic-shift removal were chosen by a 2×2 ablation of tolerance against fallback rules. That ablation traded recall of known fat-finger prints against false holds during stress. The chosen setting (hist_mult = 4) catches about 82% of mistyped prints. Genuine prints held back by mistake are about 0.6% of all trades, and they are released when a second trade confirms them.

## 4. Bias correction

A constant correction learned on the calibration window is about +0.3 bp, and it changes test MAE by less than 0.02 bp. Not applied (see `diagnostics.bias_correction_experiment`).
