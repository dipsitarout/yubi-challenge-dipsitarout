# Model assumptions and limitations

## What the engine outputs

For each live bond on the valuation date the engine outputs:
- a fair clean price, yield, Z-spread and spread DV01
- **80/90/95% prediction intervals** in both spread and price
- a three-part spread decomposition: peer credit level + bond/issuer premium + model adjustment
- a reliability score and grade
- full-revaluation stress results

## Statistical guarantees, and exactly when they hold

| Component | Guarantee | Assumption | Scope |
|---|---|---|---|
| Split conformal (CQR) | P(trade inside interval) ≥ stated level | Calibration and test trades are exchangeable | Marginal, within each calibration group (liquidity tier × rating band, with fallback to tier) |
| Online quantile tracking | Long-run miss rate → target; \|mean miss − α\| ≤ (B + η)/(ηT) | Non-conformity scores bounded by B. No distributional assumption | Time average over T trading days, not any single day |
| Spread → price mapping | Price interval has identical coverage to the spread interval | Price strictly decreasing in spread | Every bond |

**Prediction, not confidence, intervals.** The intervals cover the *next observed trade*. They are not confidence intervals for a model parameter.

**Marginal, not individual.** A 90% interval contains the trade for 90% of trades in the evaluated population. It does not mean that a given bond has a 90% probability of being correctly valued.

**Not guaranteed:**
- coverage on any particular day
- coverage during an unforeseen shock, where exchangeability fails; the online layer then lags by a few days
- coverage in subgroups other than the calibration groups. These are *measured* in report Section 7, not guaranteed. BBB is the weakest at about 86–88% at 90%.

## Modelling assumptions

1. **Discounting.** Continuous compounding on a daily Nelson–Siegel–Svensson zero curve, plus a constant Z-spread. Under this convention a parallel rate shift and an equal spread shift reprice identically.
2. **Peer model.** Spreads co-move within rating × sector × maturity, and are fitted daily by robust (Huber) ridge regression on a 15-day exponentially weighted window.
3. **Persistence.** A bond's or issuer's deviation from its peers persists, and decays as information ages.
4. **Liquidity.** Liquidity enters through observable features (days since last trade, trade count, market moves since last trade). No monotone illiquidity premium is imposed, and the measured premium is reported with cluster-bootstrap confidence intervals.
5. **Bad prints.** A print far from its expected level is more likely an error than news, unless a second print confirms it within 10 days.
6. **Downgrade scenario.** A downgraded bond moves to the peer level of the lower rating. The impact is floored at zero.

## Data limitations

- **Headline results are synthetic.** They validate the implementation against a known truth, not the ability to price real securities. The same code accepts real files through `--data-dir`. Real and synthetic results must be reported separately, never pooled.
- **Trade prices are noisy targets.** They include bid/ask and size effects. Fair value is observable only in simulation.
- **Small samples.** Dark-tier (T4) results rest on few test trades, so their Wilson ranges are wide.

## Real-data protocol (next milestone)

1. Load bonds, trades and the government curve with `--data-dir`. Non-standard column names, percent units, rating formats and date formats are normalised, and every normalisation is logged.
2. Keep the same strict chronology: warm-up → train → calibration → day-by-day streamed test. No look-ahead (enforced by tests).
3. Report data provenance, valuation date, split dates and every quarantined row with its reason.
4. Report only trade-based metrics; fair-value metrics are unavailable on real data.

## Known extensions

- Issuer-level random effects, rating-migration dynamics and sector-specific term structures in the peer model.
- Non-parallel scenarios: curve twists and sector-specific spread shocks.
- Conditional calibration on further groups (sector, maturity) once data volume supports it.
