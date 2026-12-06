# End-to-end ML pipeline

![Five-stage pipeline](images/ml_pipeline.png)

```mermaid
flowchart LR
    A[1. Clean and convert] --> B[2. Learn from peers]
    B --> C[3. Predict]
    C --> D[4. Calibrate]
    D --> E[5. Convert back to price]
```

## Stage 1: Clean and convert
*`data/normalize.py`, `data/io.py`, `curves/nss.py`, `pricing/`*

Input files are normalised and validated, and invalid rows are quarantined. Each day a Nelson–Siegel–Svensson curve is fitted to government yields. Every accepted trade price is converted into a **Z-spread** *s*, the constant spread over the zero curve that reprices the bond's cash flows to its dirty price.

## Stage 2: Learn from peers
*`features/builder.py`*

The market is replayed one business day at a time. Features for day *t* are computed before day *t*'s trades are ingested.

- **Peer credit level:** a Huber-IRLS ridge regression of spread on rating, sector, log-tenor and a rating × tenor interaction. It is refitted daily on an exponentially weighted 15-day window (half-life 5 days).
- **Bond and issuer premium:** each bond's exponentially weighted residual against its peers, falling back to the issuer's. The **anchor** is peer level + premium.
- **Fat-finger filter:** a print that deviates from its expectation by more than a robust tolerance is *held*. The tolerance is max(75 bp, 4 × peer dispersion) × √(1 + days since last trade / 20), applied after removing the day's market-wide move per rating band. The print is released if a second trade within 10 days and 40 bp confirms it. Held prints never train the model but are always scored.
- **Liquidity tier:** T1 ≤ 5 days since last trade, T2 6–30, T3 31–90, T4 > 90 or never.

## Stage 3: Predict
*`models/quantile_gbm.py`, `models/compiled.py`*

Three `HistGradientBoostingRegressor` models with pinball loss learn the 5th, 50th and 95th percentiles of *spread − anchor*. Settings: 250 iterations, learning rate 0.05, no early stopping, so runs are deterministic. Inputs are the liquidity and staleness features: days since last trade, 60-day trade count, market move since last trade, 5-day market move, rating, sector, tenor and coupon. The median is the point estimate.

## Stage 4: Calibrate
*`uncertainty/conformal.py`*

On the calibration window, the conformity scores max(q̂₀₅ − y, y − q̂₉₅) are collected per **liquidity tier × rating band**. A cell with fewer than 40 scores falls back to its tier, then to all scores. The conformal threshold widens the raw quantile band to each target level. In the test window and in live use, **online quantile tracking** adjusts each group's threshold once per day from that day's miss rate. Intervals are published *before* the day's trades are revealed. See [UNCERTAINTY_CALIBRATION.md](UNCERTAINTY_CALIBRATION.md).

## Stage 5: Convert back to price
*`pipeline.py`*

Spreads are converted to clean prices through the same cash-flow engine. Price is strictly decreasing in spread, so the interval [s_lo, s_hi] maps to [P(s_hi), P(s_lo)] with identical coverage. The integration test asserts zero disagreements. Each bond also receives:
- the three-part spread decomposition
- a reliability score and grade
- full-revaluation stress scenarios

## Data splits (seed-42 run)

| Phase | Dates | Trades |
|---|---|---|
| Warm-up | 2024-01-01 → 2024-01-19 | (none learned) |
| Train | 2024-01-22 → 2024-07-25 | 5,111 |
| Calibration | 2024-07-26 → 2024-10-02 | 1,650 |
| Test (streamed daily) | 2024-10-03 → 2024-12-27 | 2,059 |
| Valuation date | 2024-12-27 | 475 live bonds |
