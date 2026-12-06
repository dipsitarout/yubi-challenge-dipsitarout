# System architecture

The engine is a Python package, [`src/illiquid_val/`](../src/illiquid_val), with six layers. Data flows one way, from raw files to valuations. Every stage that learns from data only sees information dated *before* the day it is valuing.

![System architecture](images/architecture_overview.png)

## Layers and modules

| Layer | Module(s) | What it does |
|---|---|---|
| **Input** | `data/io.py`, `data/normalize.py` | Loads `bonds.csv`, `trades.csv` and `govt_curve.csv`. Maps column aliases, percent units, agency ratings, word frequencies, tenors and date formats. Logs every normalisation |
| **Data processing** | `instruments/bond.py`, `data/io.py` | Validates term sheets and quarantines bad rows with a reason (duplicate id, non-positive price, unknown bond, date outside the bond's life, no feasible spread) |
| | `curves/nss.py` | Fits a Nelson–Siegel–Svensson zero curve each day: a deterministic grid over the decay parameters, then linear least squares |
| | `conventions/`, `pricing/` | Builds cash-flow schedules (6 day counts, stubs, end-of-month, Modified Following, ex-coupon, zero and cumulative bonds). Solves price ⇄ Z-spread with a vectorised, safeguarded Newton method |
| **Point-in-time features** | `features/builder.py` | Replays the market day by day. A robust Huber-ridge **peer model** (rating × sector × maturity, refitted daily on an exponentially weighted 15-day window), **bond and issuer residual memory**, liquidity tiers, market-move features, and a **fat-finger filter** that holds suspicious prints until a second trade confirms them |
| **Machine learning** | `models/quantile_gbm.py` | Three scikit-learn gradient-boosted quantile models (q05, q50, q95) on the shift-invariant target *spread − anchor* |
| | `models/compiled.py` | Compiles the fitted trees into flat arrays for about 3 ms single-bond latency (parity with sklearn to 1e-9) |
| **Uncertainty engine** | `uncertainty/conformal.py` | Split conformalised quantile regression, Mondrian groups per **liquidity tier × rating band** (falling back to the tier, then to pooled scores), and **online quantile tracking** with one step per group per day. ACI is kept for benchmarking |
| **Valuation output** | `pipeline.py` | The time-ordered protocol: warm-up → train → calibration → day-by-day streamed test → as-of valuation of the live universe. Also the spread decomposition, stress scenarios and reliability scores |
| | `evaluation/` | Metrics, out-of-sample diagnostics, benchmarks, the HTML report, CSV and JSON outputs |

## Mermaid source

```mermaid
flowchart TB
    subgraph inputs [Input layer]
        direction LR
        b1[Bond master data]
        b2[Historical trade prints]
        b3[Government yield curve]
    end
    subgraph processing [Data processing]
        direction LR
        p1[Validate and normalise]
        p2[Quarantine invalid rows]
        p3[Nelson-Siegel-Svensson curve fit]
        p4[Z-spread solver]
    end
    subgraph features [Point-in-time features]
        direction LR
        f1[Fat-finger filter: hold then confirm]
        f2[Peer model: rating x sector x maturity]
        f3[Bond and issuer premium memory]
    end
    subgraph ml [Machine learning]
        direction LR
        m1[Quantile GBMs: q05, q50, q95]
        m2[Liquidity and staleness adjustment]
    end
    subgraph unc [Uncertainty engine]
        direction LR
        u1[Mondrian conformal calibration]
        u2[Groups: liquidity tier x rating band]
        u3[Daily online quantile correction]
    end
    subgraph outputs [Valuation output]
        direction LR
        o1[Fair clean price, yield, spread]
        o2[80, 90, 95 percent prediction intervals]
        o3[Spread decomposition and grade A to D]
        o4[Stress tests and HTML report]
    end
    b1 --> p1
    b2 --> p1
    b3 --> p3
    p1 --> p2
    p1 --> p4
    p3 --> p4
    p4 --> f1
    f1 --> f2
    f1 --> f3
    f2 --> m1
    f3 --> m1
    m1 --> m2
    m2 --> u1
    u2 --> u1
    u1 --> u3
    u3 --> o1
    u3 --> o2
    o1 --> o3
    o1 --> o4
    classDef out fill:#0f2a4a,stroke:#0f2a4a,color:#ffffff
    classDef key fill:#e8f1fc,stroke:#257de0,color:#0f2a4a
    class o1,o2,o3,o4 out
    class u1,u3,m1 key
```

## Design choices

- **Spread, not price, is modelled.** Rates risk comes from an observable curve, so the model only has to learn credit and liquidity. Prices come out of a deterministic, property-tested transform.
- **The residual target makes the model shift-invariant.** Trees cannot extrapolate. Predicting *spread − anchor*, where the anchor moves with the market, keeps the target stationary through a crash.
- **Quarantine, never crash.** Bad inputs are counted by reason in `metrics.json`, and the run continues.
- **One way in, one way out.** `python -m illiquid_val run` is the only entry point, wrapped by `make run`, `run.sh` and the Docker image.
