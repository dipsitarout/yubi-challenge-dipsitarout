# Uncertainty calibration

![Calibration loop](images/uncertainty_calibration.png)

```mermaid
flowchart LR
    a[Quantile model predictions on held-out calibration trades] --> b[Conformity scores: how far each trade fell outside]
    b --> c[Group by liquidity tier x rating band]
    c --> d[Conformal threshold per group]
    d --> e[Publish 80, 90, 95 percent prediction intervals]
    e --> f[Next day: actual trades revealed]
    f --> g{Miss rate above target?}
    g -- yes --> h[Widen: q increases]
    g -- no --> i[Narrow: q decreases]
    h --> e
    i --> e
    classDef pub fill:#0f2a4a,stroke:#0f2a4a,color:#ffffff
    classDef chk fill:#e8f1fc,stroke:#257de0,color:#0f2a4a
    classDef up fill:#fff7e6,stroke:#fbb315,color:#5a4300
    classDef dn fill:#e9f8ec,stroke:#0aac23,color:#0b4d17
    class e pub
    class g chk
    class h up
    class i dn
```

## Why not a bell curve?

A Gaussian interval, ±z·σ with one σ for all bonds, assumes that every bond's error is equally uncertain. It is not. A bond that traded yesterday is pinned down; a bond idle for three months could have drifted a long way. With one width for all bonds, the Gaussian interval is too wide for active bonds and far too narrow for stale ones:

| Liquidity tier (90% interval) | Test trades | Gaussian | **This engine** |
|---|---|---|---|
| T1 Active (≤ 5 days) | 981 | 89.8% | **90.3%** |
| T2 Recent (6–30 days) | 855 | 78.4% | **88.7%** |
| T3 Stale (31–90 days) | 181 | 76.8% | **89.0%** |
| T4 Dark (> 90 days or never) | 42 | 78.6% | **88.1%** |

![Coverage by tier](images/coverage_by_tier.png)

## Why liquidity tier × rating band?

Grouping by liquidity alone left **BBB** bonds at about 78–82% coverage (90% target) across four independent simulated markets, while AAA–AA over-covered at about 93–95%. Lower ratings move more in a shock. Adding the rating band to the calibration groups raised BBB to about 87–88% and lowered the interval score on all four markets. See [ABLATIONS.md](ABLATIONS.md). BBB is still the weakest subgroup (86.5% in the seed-42 run), and the report shows it in red.

## Why an online correction?

The static guarantee needs calibration and test conditions to match. A crash breaks that. Quantile tracking learns from the previous day's misses and adjusts the width:

![Rolling coverage](images/rolling_coverage.png)

The test window was evaluated with seven online-calibration variants. All shared the same model and calibration data.

| Method | 90% coverage | 95% coverage | Unbounded at 95% |
|---|---|---|---|
| Static conformal | 81.3% | 86.3% | 0% |
| ACI, γ = 0.005 | 87.1% | 93.4% | 10.4% |
| ACI, γ = 0.02 | 89.8% | 95.0% | 26.4% |
| **Quantile tracking, lr = 2 (default)** | **89.5%** | **93.7%** | **0%** |
| Quantile tracking, lr = 4 | 90.3% | 94.8% | 0% |

ACI reaches nominal coverage only by publishing *infinite* intervals for up to a quarter of trades, which a valuation desk cannot use. Quantile tracking never does. A larger step buys coverage at the cost of width. The default was fixed during development, and re-picking it from this table would amount to fitting to the test set.

## What the numbers mean

A 90% prediction interval contains the **next trade** for about 90% of trades in its group. It is **not** a confidence interval for a parameter, and it is **not** a promise that a particular bond is 90% likely to be inside.
