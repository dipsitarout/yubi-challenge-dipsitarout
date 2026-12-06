<div align="center">

# Illiquid Bond Valuation with Calibrated Prediction Intervals

**An ML-powered quantitative valuation engine for pricing illiquid corporate bonds, with statistically calibrated uncertainty.**

Yubi Engineering Campus Challenge · Problem 2: Illiquid Asset Valuation & Uncertainty Calibration
**Dipsita Rout** · VIT Chennai · 23BAI1234

[![CI](https://github.com/dipsitarout/yubi-challenge-dipsitarout/actions/workflows/ci.yml/badge.svg)](https://github.com/dipsitarout/yubi-challenge-dipsitarout/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-257de0)
![Tests](https://img.shields.io/badge/tests-93%20passing-0aac23)
![Docker](https://img.shields.io/badge/docker-one--command%20run-0f2a4a)
![Deps](https://img.shields.io/badge/dependencies-hash--pinned-555)
<br>
![NumPy](https://img.shields.io/badge/NumPy-2.1-0f2a4a)
![SciPy](https://img.shields.io/badge/SciPy-1.14-0f2a4a)
![pandas](https://img.shields.io/badge/pandas-2.2-0f2a4a)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.5-0f2a4a)
![Hypothesis](https://img.shields.io/badge/property%20tests-Hypothesis-0f2a4a)

[Overview](#1-executive-overview) · [Results](#2-key-results) · [Quick start](#3-quick-start) · [Architecture](#4-system-architecture) · [Pipeline](#5-end-to-end-ml-pipeline) · [Maths](#6-mathematical-foundation) · [Calibration](#7-uncertainty-calibration) · [Validation](#10-validation-and-stress-testing) · [Limitations](#14-limitations-and-assumptions)

</div>

---

## 1. Executive overview

**The problem.** Most corporate bonds hardly ever trade, yet funds, banks and regulators need a value for them every day. With no recent trade there is no market price to read off a screen.

**Why the usual shortcut fails.** Reusing the last traded price ignores everything that has happened since: rate moves, credit news, sector stress. In our test window that shortcut was off by **108.5 bp** on bonds idle for one to three months.

**Why a single number is not enough.** A price of 100.46 means very different things if the true value could be 100.40 or anywhere from 95 to 105. Risk limits, collateral haircuts and audit sign-off all depend on knowing **how uncertain** a valuation is.

**What this engine does.** For every bond, including bonds that have **never traded**, it estimates a fair price and attaches **80 / 90 / 95% prediction intervals**: ranges that the next observed trade should fall inside at the stated rate. Each interval is checked against later trades the model never saw. Every valuation also comes with:
- an explanation of the spread
- a reliability grade from A to D
- full-revaluation stress tests

| Problem 2 asks for… | This engine delivers |
|---|---|
| Price **non-actively traded** instruments | All 475 live bonds valued, including **74 dark** (no trade for 90+ days) and **33 never traded** |
| **Point estimates** | Fair clean price, yield, Z-spread, DV01 |
| **Confidence metrics** | 80/90/95% prediction intervals, half-widths, reliability grade, out-of-sample hit rate per liquidity tier |
| **Rigorous, mathematically sound** | Conformal prediction (finite-sample guarantee under exchangeability) plus online quantile tracking (long-run bound). Assumptions are stated explicitly |

---

## 2. Key results

> ⚠️ **Data disclosure.** These results come from a **simulated** bond market (seed 42), not exchange data. Public tick data for illiquid Indian corporate bonds is not freely available. The simulator knows every bond's *true* fair value, so the engine can be scored against the truth as well as against observed trades. The same code runs unchanged on real files (`--data-dir`).

<table>
<tr>
<td align="center" width="25%"><h2>89.5%</h2>of trades inside the <b>90%</b> interval<br><sub>2,059 unseen test trades</sub></td>
<td align="center" width="25%"><h2>88–90%</h2>coverage at 90% in <b>every</b> liquidity tier<br><sub>bell-curve baseline: 77%</sub></td>
<td align="center" width="25%"><h2>−29%</h2>pricing error vs<br>last traded price<br><sub>46.4 vs 65.6 bp</sub></td>
<td align="center" width="25%"><h2>−37%</h2>error vs <b>true</b><br>fair value<br><sub>1.04 vs 1.66 price points</sub></td>
</tr>
</table>

| Stated level | 80% | 90% | 95% |
|---|---|---|---|
| **Observed coverage (this engine)** | **79.7%** | **89.5%** | **93.7%** |
| Gaussian (bell-curve) baseline | 78.6% | 83.7% | 86.4% |
| 95% statistical range of the estimate | 77.9 – 81.4% | 88.1 – 90.7% | 92.6 – 94.7% |

<p align="center"><img src="docs/images/prediction_coverage.png" width="820" alt="Stated vs observed prediction-interval coverage"></p>
<p align="center"><img src="docs/images/pricing_accuracy.png" width="820" alt="Pricing error: engine vs peer-group vs last traded price"></p>

**Engineering:** 93 automated tests · one-command Docker run (about 1 minute on CI, including the build and all tests) · hash-pinned dependencies · bit-deterministic output.

---

## 3. Quick start

### Option A: Docker (recommended, identical on every machine)

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/), installed and **running** (the whale icon should be steady).

```bash
git clone https://github.com/dipsitarout/yubi-challenge-dipsitarout.git
cd yubi-challenge-dipsitarout
make run
```

<details>
<summary><b>No <code>make</code>?</b> (common on Windows) Use one of these instead.</summary>

**macOS / Linux / Git Bash:**
```bash
sh run.sh
```

**Windows PowerShell:**
```powershell
docker build -t yubi-illiquid-valuation .
mkdir out -Force
docker run --rm -v "${PWD}/out:/app/out" yubi-illiquid-valuation run --out /app/out
```
</details>

### Option B: Plain Python, no Docker (Python 3.12)

**macOS / Linux:**
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install --require-hashes -r requirements.lock
PYTHONPATH=src python -m illiquid_val run --out out
```

**Windows PowerShell:**
```powershell
py -3.12 -m venv .venv; .venv\Scripts\Activate.ps1
pip install --require-hashes -r requirements.lock
$env:PYTHONPATH="src"; python -m illiquid_val run --out out
```
Run the commands from the repository root. Run the tests with `python -m pytest -q`.

### What you get in `out/`

| File | Open with | What it is |
|---|---|---|
| **`report.html`** | any browser | **Start here.** An 18-section validation report, readable by non-specialists |
| `valuations_asof.csv` | Excel | Every bond: price, intervals, yield, spread breakdown, grade, stress results |
| `metrics.json` | text editor | Every number in the report, machine-readable |
| `test_predictions.csv`, `calibration_curve.csv`, `daily_coverage.csv` | Excel | Raw out-of-sample evidence |

| More commands | What they do |
|---|---|
| `make test` | All **93 tests** inside the container |
| `make calm` | Control run with no market crash |
| `make scale` | **10× workload**: about 5,600 bonds and 92,000 trades |
| `python -m illiquid_val run --seed 7` | A completely different simulated market |
| `python -m illiquid_val run --data-dir my_data/` | Your own data ([§13](#13-bring-your-own-data)) |

<details>
<summary><b>Troubleshooting</b></summary>

| Symptom | Fix |
|---|---|
| `Cannot connect to the Docker daemon` | Start Docker Desktop and wait until it says *running* |
| `make: command not found` | Use `sh run.sh` or the PowerShell commands above |
| `No module named illiquid_val` | Set `PYTHONPATH=src` as shown above, and run from the repository root |
| `pip` hash mismatch | Make sure you are on **Python 3.12**, then retry. The lock file is hash-pinned on purpose |
| PowerShell: *"running scripts is disabled"* when activating | Run `Set-ExecutionPolicy -Scope Process Bypass` once in that window |
| `Permission denied` on `out/` | Delete the `out/` folder and run again. The scripts recreate it with the right permissions |
</details>

---

## 4. System architecture

<p align="center"><img src="docs/images/architecture_overview.png" width="900" alt="System architecture"></p>

Six layers, each a package in [`src/illiquid_val/`](src/illiquid_val):

| Layer | Modules | Responsibility |
|---|---|---|
| Input | `data/io.py`, `data/normalize.py` | Load bonds, trades and the government curve. Normalise real-world formats |
| Data processing | `data/`, `curves/nss.py`, `pricing/` | Quarantine bad rows with a reason; fit a daily NSS zero curve; solve every trade price into a Z-spread |
| Point-in-time features | `features/builder.py` | Replay the market day by day: peer model, bond and issuer premium memory, fat-finger hold-and-confirm |
| Machine learning | `models/quantile_gbm.py`, `models/compiled.py` | Three quantile gradient-boosted models; trees compiled to flat arrays for about 3 ms single-bond latency |
| Uncertainty engine | `uncertainty/conformal.py` | Mondrian conformal calibration per liquidity tier × rating band; daily online quantile tracking |
| Valuation output | `pipeline.py`, `evaluation/` | Prices, intervals, decomposition, grades, stress tests, diagnostics, HTML report |

Details and Mermaid source: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 5. End-to-end ML pipeline

<p align="center"><img src="docs/images/ml_pipeline.png" width="900" alt="Five-stage pipeline"></p>

1. **Clean and convert.** Normalise files, fit the government curve each day, and convert each trade price to a Z-spread with a vectorised, safeguarded Newton solver.
2. **Learn from peers.** A robust (Huber) ridge regression on rating, sector and maturity gives every bond a peer credit level, including bonds that never traded. Each bond's persistent premium over its peers is carried forward from its own trades. Suspicious prints are held out until a second trade confirms them.
3. **Predict.** Gradient-boosted quantile models (5th, 50th and 95th percentiles) learn the liquidity and staleness adjustment on top of that anchor. The target is *spread − anchor*, so the trees never need to extrapolate spread levels during a crash.
4. **Calibrate.** Conformal prediction widens the raw quantiles using held-out errors, separately per liquidity tier × rating band. During live use, an online rule corrects the widths once per day from the previous day's misses.
5. **Convert back to price.** Price falls strictly as spread rises, so the spread interval maps to a price interval with **identical coverage**.

**Strict time order:** warm-up → train (2024-01-22 → 07-25) → calibration (07-26 → 10-02) → test (10-03 → 12-27), replayed one day at a time. A test rewrites all future prices and asserts that past features are bit-identical (no look-ahead).

<details>
<summary>Mermaid version</summary>

```mermaid
flowchart LR
    A[1. Clean and convert] --> B[2. Learn from peers]
    B --> C[3. Predict]
    C --> D[4. Calibrate]
    D --> E[5. Convert back to price]
```
</details>

More: [docs/ML_PIPELINE.md](docs/ML_PIPELINE.md).

---

## 6. Mathematical foundation

**Bond pricing** (`pricing/pricer.py`):

$$P_{\text{dirty}} = \sum_i CF_i \, e^{-\left(z(t_i) + s\right) t_i}, \qquad P_{\text{clean}} = P_{\text{dirty}} - \text{accrued}$$

- $CF_i$: the cash flow at time $t_i$ (in years)
- $z(t)$: the Nelson–Siegel–Svensson risk-free zero rate
- $s$: the Z-spread, the constant extra yield for credit and liquidity risk

The engine models $s$ rather than price, because spreads are comparable across bonds while prices are not.

**Spread decomposition** (each valuation row):

$$s = \underbrace{\text{peer credit level}}_{\text{rating}\times\text{sector}\times\text{maturity}} + \underbrace{\text{bond/issuer premium}}_{\text{persistent deviation from peers}} + \underbrace{\text{model adjustment}}_{\text{liquidity, staleness, momentum}}$$

**Split conformal prediction** (`uncertainty/conformal.py`). The conformity score is $E_i = \max(\hat q_{lo}(x_i) - y_i,\; y_i - \hat q_{hi}(x_i))$. The threshold $Q$ is the $\lceil (n+1)(1-\alpha) \rceil$-th smallest score in the group. Then:

$$\Pr\left(y_{\text{next}} \in [\hat q_{lo} - Q,\; \hat q_{hi} + Q]\right) \ge 1 - \alpha \quad \text{if calibration and test trades are exchangeable.}$$

**Online quantile tracking**, applied once per group per day:

$$Q \leftarrow Q + \eta \left(\text{miss rate}_{\text{day}} - \alpha\right)$$

$\eta$ scales with the spread of the group's calibration scores. For scores bounded by $B$, the average miss rate over $T$ days satisfies $|\overline{\text{miss}} - \alpha| \le (B + \eta)/(\eta T)$, with no distributional assumption.

> **Scope.** Coverage is **marginal**: about 90% of trades in a group fall inside their 90% intervals. It is **not** a per-bond probability, and the static guarantee assumes exchangeability, which a crash breaks. The online layer restores long-run coverage with a lag of days. See [docs/MATHEMATICAL_FOUNDATION.md](docs/MATHEMATICAL_FOUNDATION.md) and [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md).

---

## 7. Uncertainty calibration

<p align="center"><img src="docs/images/uncertainty_calibration.png" width="900" alt="Conformal calibration loop"></p>

**Why bell-curve intervals fail on stale bonds.** A Gaussian interval uses one error width for every bond. A bond that traded yesterday and one idle for three months get the same range, so the stale bond's range is far too narrow. Grouping the calibration by **liquidity tier × rating band** lets the data set the width for each group:

<p align="center"><img src="docs/images/coverage_by_tier.png" width="680" alt="Coverage by liquidity tier"></p>

The Gaussian baseline drops to **77%** on stale bonds. The engine stays at **88–90%** in every tier. More: [docs/UNCERTAINTY_CALIBRATION.md](docs/UNCERTAINTY_CALIBRATION.md).

---

## 8. Model comparison

| | Last traded price | Peer-group (matrix) pricing | **This engine** |
|---|---|---|---|
| Error vs next trade | 65.6 bp | 58.4 bp | **46.4 bp** |
| Error vs true fair value | 1.66 pts | 1.44 pts | **1.04 pts** |
| Bonds idle 1–3 months | 108.5 bp | n/a | **50.8 bp** |
| Bonds that never traded | ✖ no price | ✔ peer level only | ✔ peer level + learned adjustment |
| Uncertainty estimate | ✖ none | ✖ none (Gaussian add-on: 77% on stale bonds) | ✔ calibrated 80/90/95% intervals per tier |
| Under a market crash | stale until the next trade | lags the shock | intervals self-correct daily (worst 10-day 90% coverage: **70.8%** vs 51.7% static) |

---

## 9. Visual results dashboard

A real record from `out/valuations_asof.csv`: the report's representative actively traded bond.

<p align="center"><img src="docs/images/valuation_dashboard.png" width="860" alt="Valuation card for bond INE09500"></p>

- **Spread breakdown:** 104 bp peer level, −20 bp for this issuer's persistent discount to peers, +3 bp model adjustment = **87 bp**.
- **Reliability:** grade **A**, because the bond trades actively, its interval is narrow, it has plenty of peers and it sits inside the training domain.

Every image here is regenerated from run outputs by [`docs/images/build_assets.py`](docs/images/build_assets.py); no number is typed in by hand.

---

## 10. Validation and stress testing

<p align="center"><img src="docs/images/rolling_coverage.png" width="760" alt="Rolling coverage through a simulated crash"></p>

| Check | Result |
|---|---|
| **Unseen trades** (strict time split) | 2,059 test trades: 79.7 / 89.5 / 93.7% coverage |
| **Simulated crash** (shaded) | Static intervals fall to 51.7%; online-corrected intervals dip to 70.8% and recover within days, without retraining |
| **No-crash control** (`make calm`) | 79.4 / 89.9 / **95.2%**: on target at every level and tier |
| **10× larger market** (`make scale`) | 5,577 bonds, about 92k trades: 79.8 / 89.3 / 93.6% in 81 s |
| **Three unseen simulation seeds** | 90% coverage 88.9 – 89.4% |
| **Adversarial inputs** | Garbage rows, duplicates and impossible prices are quarantined with reasons. Fat-fingers are held. Six foreign file formats load correctly |
| **No look-ahead** | A test rewrites all future prices; past features stay bit-identical |
| **Reproducibility** | Two runs with the same seed give bit-identical outputs (tested) |
| **Full-revaluation stress** | ±25/50/100/200 bp, one- and two-notch downgrades, liquidity drought, plus effective duration and convexity |

**True fair value vs observed trade price.** A trade price is a noisy reading of value: bid/ask side, trade size and dealer all move it. The engine is scored against both. Observed trades are what can be checked in real markets. The simulator's latent fair value shows whether the engine estimates *value* or just fits *noise*. It wins on both: 46.4 vs 65.6 bp against trades, and 1.04 vs 1.66 points against true value. More: [docs/MODEL_VALIDATION.md](docs/MODEL_VALIDATION.md).

---

## 11. Engineering and reproducibility

| | |
|---|---|
| **One command** | `make run`: Docker build + full pipeline + report, about 1 minute on GitHub Actions (budget: 3 minutes) |
| **Pinned environment** | Python 3.12. Base image pinned by digest. All 18 packages pinned by **version + sha256** (`pip --require-hashes`) |
| **CI** | Every push: clean build → timed run → full test suite ([workflow](.github/workflows/ci.yml)) |
| **93 tests** | Unit · **property-based** (Hypothesis) · edge cases · **adversarial** · integration |
| **Invariants tested** | lo ≤ point ≤ hi; nested intervals; zero price/spread disagreements; round-trip pricing to 1e-8 bp; conformal coverage on adversarial models; tracker bound under adversarial sequences |
| **Deterministic** | All random number generators seeded; no early stopping; bit-identical reruns asserted |
| **Robust input** | Messy files normalised; bad rows quarantined and counted, never silently dropped |
| **Secure container** | Non-root user; binary-only wheels |

---

## 12. Repository structure

```
├── src/illiquid_val/
│   ├── conventions/    day counts (6), coupon schedules, stubs, end-of-month, Modified Following
│   ├── instruments/    bond term sheet + validation
│   ├── curves/         Nelson–Siegel–Svensson zero-curve fit
│   ├── pricing/        cash flows; vectorised price ⇄ spread ⇄ yield solvers
│   ├── data/           CSV loading, normalisation, quarantine, market simulator
│   ├── features/       point-in-time replay, peer model, fat-finger filter
│   ├── models/         quantile gradient boosting + compiled flat-array trees
│   ├── uncertainty/    split / Mondrian conformal, online tracking, ACI (benchmark)
│   ├── evaluation/     metrics, diagnostics, benchmarks, HTML report
│   ├── pipeline.py     the strict time-ordered protocol
│   └── cli.py          command line
├── tests/              unit · property · edge · adversarial · integration (93)
├── docs/               architecture, pipeline, maths, calibration, validation,
│   │                   assumptions, ablations, defence notes
│   └── images/         figures + build_assets.py (regenerates them from out/)
├── Dockerfile          pinned base image, non-root user
├── requirements.lock   18 packages, version + sha256 pinned
├── Makefile, run.sh    one-command entry points
├── .github/workflows/  CI: build + timed run + tests on every push
└── SUBMISSION.md       the 8-section technical write-up
```

---

## 13. Bring your own data

Put three CSV files in a folder and run `python -m illiquid_val run --data-dir that_folder`.

| File | Required columns | Optional |
|---|---|---|
| `bonds.csv` | `bond_id, issuer_id, sector, rating, issue_date, maturity, coupon, freq, day_count` | `face, ex_coupon_days` |
| `trades.csv` | `trade_id, date, bond_id, clean_price` | `size_cr` |
| `govt_curve.csv` | `date, tenor, zero_yield` (continuously compounded) | |

**Messy real-world files are normalised automatically**, and every conversion is logged in `metrics.json`:
- column names such as `ISIN`, `Coupon Rate`, `Trade Date` and `Price`
- coupons and yields given in percent
- agency ratings: `CRISIL AA+ (CE)` → `AA+`
- frequencies such as `Semi-Annual` and day-count names such as `Actual/365`
- tenors such as `3M` and `10Y`
- dates such as `06-Dec-2030` and `06/12/2030`

Missing optional columns get safe defaults. Rows that are actually broken are quarantined, never silently dropped.

<details>
<summary><b>All output columns in <code>valuations_asof.csv</code></b></summary>

| Column(s) | Meaning |
|---|---|
| `fair_clean_price`, `ytm`, `fair_spread_bps`, `spread_dv01`, `accrued` | The valuation |
| `price_lo_/price_hi_{80,90,95}`, `spread_lo_/spread_hi_*` | Prediction intervals |
| `half_width_90_bps`, `half_width_90_price_pct` | Interval half-width in bp and in % of price |
| `tier_oos_coverage_90` | Out-of-sample 90% hit rate of the bond's liquidity tier |
| `peer_credit_spread_bps`, `bond_specific_premium_bps`, `model_adjustment_bps` | Why the spread is what it is (these add up to `fair_spread_bps`) |
| `last_trade_spread_bps`, `market_move_since_last_trade_bps` | What changed since the bond last traded |
| `reliability_score`, `reliability_grade`, `peer_trades_15d`, `in_training_domain` | Model-risk flags |
| `stress_{up,down}{25,50,100,200}bp_pct`, `stress_downgrade{1,2}_pct`, `stress_liquidity_pct` | Scenario price changes (%) |
| `eff_duration`, `eff_convexity` | Risk diagnostics |
| `interval_unbounded` | `True` if the data is too thin to bound an interval (never happened in testing) |
</details>

---

## 14. Limitations and assumptions

These are reported in full rather than hidden:

- **Simulated validation only.** The results validate the implementation against a known truth. They are not evidence of performance on real securities. A real-data backtest, run under the same chronology and reported separately, is the next milestone.
- **Exchangeability.** The static conformal guarantee assumes that calibration and test conditions match. A crash breaks this; the online layer restores long-run coverage with a lag.
- **Marginal coverage.** Coverage holds on average over trades in a group, not for each individual bond.
- **95% level.** It ends at 93.7%, slightly below target. A larger correction step reaches 94.8% for about 25% more width ([ablations](docs/ABLATIONS.md)).
- **Weakest subgroup: BBB bonds**, at 86.5% for the 90% interval. Calibrating per rating band raised this from about 78–82%.
- **Mean bias.** The mean error of +18.5 bp is a crash-tail effect: the median is +1.8 bp. A correction learned out of sample gave no improvement, so none is applied.
- **Fat-finger filter.** It catches 82% of bad prints at 27% precision, by design: a false alarm only delays a genuine print (0.6% of trades), while a missed one corrupts the model.
- **Liquidity premium.** Raw tier premiums are not statistically significant. A same-issuer comparison shows +3 / +5 / +15 bp.
- **Small dark-bond sample.** Tier T4 has only 42 test trades, so its coverage estimate is imprecise.
- **Scenario design.** Shocks are parallel; curve twists are not modelled.

Full detail: [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md).

---

## 15. Future scope

*Planned work, not current functionality:*

- [ ] Backtest on real Indian corporate bond trade data (for example, exchange-reported OTC trades), reported separately from the synthetic results
- [ ] Live, intraday valuation updates as new trades arrive
- [ ] Issuer-level random effects, rating-migration dynamics and sector-specific term structures in the peer model
- [ ] An interactive valuation interface: bond search, interval explorer, scenario sliders
- [ ] Portfolio-level risk aggregation: VaR-style limits built from the per-bond intervals and stress results
- [ ] Production deployment with drift monitoring and alerting on coverage

---

<div align="center">

**Documentation:**
[Technical submission](SUBMISSION.md) · [Architecture](docs/ARCHITECTURE.md) · [ML pipeline](docs/ML_PIPELINE.md) · [Mathematical foundation](docs/MATHEMATICAL_FOUNDATION.md) · [Uncertainty calibration](docs/UNCERTAINTY_CALIBRATION.md) · [Model validation](docs/MODEL_VALIDATION.md) · [Assumptions & limitations](docs/ASSUMPTIONS.md) · [Ablation studies](docs/ABLATIONS.md) · [Defence notes](docs/DEFENSE.md)

</div>
