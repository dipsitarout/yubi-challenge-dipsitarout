# Illiquid Bond Valuation with Calibrated Uncertainty

**Yubi Engineering Campus Challenge: Problem 2, Illiquid Asset Valuation & Uncertainty Calibration**

This repository contains an inference engine that prices corporate bonds that rarely or never trade. For every bond it outputs a fair clean price, a yield, a spread and **80/90/95% price intervals**. The intervals carry distribution-free coverage guarantees, conditional on liquidity tier, and they stay calibrated under regime shifts.

## One-command run

```bash
make run          # docker build (pinned) + end-to-end run on sample data, ~1 min after the image is cached
```

Without `make`:

```bash
./run.sh          # same thing: docker build -t yubi-illiquid-valuation . && docker run ... run
```

You can also run it locally without Docker (Python 3.12):

```bash
pip install --require-hashes -r requirements.lock
PYTHONPATH=src python -m illiquid_val run --out out
```

| Command | What it does |
|---|---|
| `make run` | Generates a seeded synthetic market, then validates, trains, calibrates, streams the test window, values the universe, benchmarks and writes the report |
| `make test` | Runs the 93 unit, property, edge, adversarial and integration tests inside the container |
| `make calm` | Control run with no stress regime, where the exchangeability assumption holds |
| `make scale` | Runs a 10× universe (about 5.6k bonds and 92k trades) as a stress workload |
| `python -m illiquid_val run --data-dir DIR` | Runs on **your own out-of-sample data** (see the schema below) |
| `python -m illiquid_val run --seed 7` | Runs on a fresh synthetic universe |

Outputs are written to `out/`:

- `report.html`: calibration curve, coverage by tier, rolling coverage, and tables
- `valuations_asof.csv`: every live bond with its price, yield, spread DV01 and 80/90/95 price and spread bands
- `metrics.json`
- `test_predictions.csv`
- `calibration_curve.csv`
- `daily_coverage.csv`

## Execution flow

```
CSV in ──► data.io ──────────► features.builder ───────► models.quantile_gbm ─► uncertainty.conformal ─► pricing ─► out/
          schema checks       point-in-time replay        3 quantile GBMs        Mondrian CQR per tier     spread→price
          quarantine          (day t sees only < t)       on residual target     + online quantile         (monotone map)
          NSS curve fit       matrix + residual memory    compiled flat-array    tracking (regime drift)
          Z-spread solve      robust fat-finger filter    forest for latency
```

1. **Ingest** (`data/io.py`). Term sheets are validated (`instruments/bond.py`). Bad rows are quarantined and counted by reason, never silently dropped or allowed to crash the run. A Nelson-Siegel-Svensson curve is fitted each day with deterministic grid search plus linear least squares. Every print is converted to a Z-spread with a vectorised, safeguarded Newton solver.
2. **Features** (`features/builder.py`). The market is replayed day by day, and features for day *t* use only data from before *t* (a test enforces this).
   - A robust Huber-IRLS ridge **matrix model** (spread regressed on rating, sector and tenor) prices bonds with no trades.
   - Each bond and issuer remembers its last residual against the matrix.
   - A fat-finger filter quarantines prints that deviate idiosyncratically. It removes the day's per-rating-band systemic move first, so a market-wide shock is not mistaken for bad prints.
3. **Model** (`models/`). Three gradient-boosted quantile models (q05, q50, q95) predict `spread − anchor`. This target is shift-invariant, so the trees never need to extrapolate spread *levels*. For latency, the fitted trees are compiled into flat arrays.
4. **Uncertainty** (`uncertainty/conformal.py`). Split CQR gives a finite-sample guarantee. Mondrian conditioning makes it hold per liquidity tier × rating band, with a fallback to the tier for thin cells. **Online quantile tracking** keeps coverage under drift. The spread interval maps to a price interval exactly, because price is strictly monotone in spread.
5. **Evaluate and report** (`pipeline.py`, `evaluation/`). The data is split strictly by time: train, then calibrate, then a test window streamed day by day. Results are compared against Gaussian, stale-last-trade, matrix-only and anchor-only baselines.

## Bring-your-own data schema

| File | Columns |
|---|---|
| `bonds.csv` | `bond_id, issuer_id, sector, rating, issue_date, maturity, coupon, freq, day_count` and optionally `face, ex_coupon_days` |
| `trades.csv` | `trade_id, date, bond_id, clean_price` and optionally `size_cr` |
| `govt_curve.csv` | `date, tenor, zero_yield` (continuously compounded) |
| `truth_*.csv` | Optional. Latent fair values, used only for evaluation |

- `day_count` accepts: ACT/365F, ACT/360, ACT/ACT-ISDA, ACT/ACT-ICMA, 30/360 (ISDA Bond Basis) and 30E/360.
- `freq` accepts: 0 (zero or cumulative), 1, 2, 4 and 12.
- `rating` uses the domestic scale, AAA to B.

**Real-world formats are normalised automatically** (`data/normalize.py`), and every conversion is logged in `metrics.json → data_quality.normalizations`:

- **Column aliases**, case- and space-insensitive: `ISIN`, `Issuer`, `Coupon Rate`, `Trade Date`, `Price`, `Yield`, `Frequency`, `Basis` and others.
- **Percent units:** coupons or yields quoted in percent (for example `8.75`) are detected and converted to decimals.
- **Agency ratings:** `CRISIL AA+ (CE)` becomes `AA+`. Short-term ratings such as `A1+` are rejected, not guessed.
- **Word frequencies:** `Semi-Annual`, `Quarterly`, `Zero` and similar are mapped. Day-count names such as `Actual/365` and `30/360 US` are mapped too.
- **Tenors:** `3M`, `10Y` and `90D` are converted to years.
- **Dates:** ISO, `06-Dec-2030` and day-first `06/12/2030` are all accepted.
- **Missing optional columns:** `sector` defaults to UNKNOWN, `issuer_id` to the bond itself, `day_count` to ACT/365F and `trade_id` to auto-generated IDs.

**Assumption:** curve yields are treated as continuously compounded zero rates.

**Per-bond output columns** in `valuations_asof.csv` (intervals are *prediction intervals* for the next trade; coverage is marginal over a group, not a per-bond probability):

- `price_lo_/price_hi_{80,90,95}` and `spread_lo_/spread_hi_*`: the calibrated prediction intervals.
- `half_width_90_bps` and `half_width_90_price_pct`: the band half-width in bps and as a percentage of price.
- `tier_oos_coverage_90`: the coverage the bond's liquidity tier achieved out of sample.
- `interval_unbounded`: flags any band the data is too thin to bound.
- `peer_credit_spread_bps + bond_specific_premium_bps + model_adjustment_bps = fair_spread_bps`: why the bond is priced where it is.
- `reliability_score` / `reliability_grade` (A–D), `peer_trades_15d`, `in_training_domain`: model-risk triage flags.
- `stress_{up,down}{25,50,100,200}bp_pct`, `stress_downgrade{1,2}_pct`, `stress_liquidity_pct`, `eff_duration`, `eff_convexity`: full-revaluation stress results.

Further documentation: [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) (guarantees, assumptions, limitations, real-data protocol), [docs/ABLATIONS.md](docs/ABLATIONS.md) (how the defaults were chosen), [docs/DEFENSE.md](docs/DEFENSE.md).

## Repository layout

```
src/illiquid_val/
  conventions/   day counts, schedules (EOM, stubs, Modified Following)
  instruments/   Bond term sheet + validation
  pricing/       cash-flow engine, vectorised price/spread/yield solvers
  curves/        Nelson-Siegel-Svensson fit
  data/          synthetic market generator, CSV ingestion + quarantine
  features/      point-in-time feature replay, matrix model, outlier filter
  models/        quantile GBM + compiled flat-array forest
  uncertainty/   CQR, Mondrian, quantile tracking, ACI (ablation)
  evaluation/    metrics, benchmarks, HTML report
  pipeline.py    orchestration and time-ordered protocol
  cli.py
tests/  unit/ property/ (Hypothesis) edge/ adversarial/ integration/
```

## Reproducibility

- The base image is pinned by its multi-arch digest (amd64 and arm64).
- All 25 Python packages are pinned by version and sha256 in `requirements.lock`, and installed with `--require-hashes --only-binary=:all:`.
- Every random number generator is seeded, and the GBMs run without early stopping. `test_deterministic_bit_identical` asserts that two runs produce identical output.
- `.github/workflows/ci.yml` runs `make run` and `make test` on a clean Ubuntu runner.

See [SUBMISSION.md](SUBMISSION.md) for the technical write-up.
