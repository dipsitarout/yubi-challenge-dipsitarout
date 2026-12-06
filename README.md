<div align="center">

# Illiquid Bond Valuation with Calibrated Prediction Intervals

**Yubi Engineering Campus Challenge · Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

*Prices bonds that rarely or never trade, and states how far each price may be off. The ranges are checked on trades the model has never seen.*

[![CI](https://github.com/dipsitarout/yubi-challenge-dipsitarout/actions/workflows/ci.yml/badge.svg)](https://github.com/dipsitarout/yubi-challenge-dipsitarout/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-257de0)
![Tests](https://img.shields.io/badge/tests-93%20passing-0aac23)
![Docker](https://img.shields.io/badge/docker-one--command%20run-f47230)
![Deps](https://img.shields.io/badge/dependencies-hash--pinned-555)

**Dipsita Rout** · VIT Chennai · 23BAI1234

</div>

---

## The problem, in plain words

Most corporate bonds hardly ever trade. A fund still has to put a value on them every day, but with no recent trade there is no market price to look up. Guessing is risky, and so is reusing a stale price from weeks ago.

Problem 2 asks for:

> *"an inference engine to price non-actively traded fixed-income instruments, outputting point estimates accompanied by rigorous, mathematically sound confidence metrics."*

This engine does exactly that. For **every** bond, including bonds that have **never traded**, it outputs:

| | Example (from a real run) |
|---|---|
| A **fair price** | `100.46` per 100 face value |
| A **90% prediction interval** | `99.87 – 101.13` |
| Why it is priced there | peer credit level 104 bp − 20 bp bond premium + 3 bp liquidity adjustment |
| How reliable the mark is | grade **A** (95/100) |
| What happens in a shock | +100 bp rates → −2.19%; one-notch downgrade → −0.96% |

**Why the ranges can be trusted:** the engine was trained on the earlier part of the history, then made to price **2,059 later trades it had never seen**, one day at a time, including a sudden market crash. A "90% range" is honest only if about 90% of those real trades land inside it. **89.5% did.**

---

## Run it in one command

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

On GitHub Actions the **first run, including the Docker build, the full pipeline and all 93 tests, takes about 1 minute** ([see CI](https://github.com/dipsitarout/yubi-challenge-dipsitarout/actions)). That is well inside the 3-minute limit.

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

### What you get

When the run finishes (about 20–30 s), a summary table is printed and these files appear in **`out/`**:

| File | Open it with | What it is |
|---|---|---|
| **`report.html`** | any web browser | **Start here.** An 18-section validation report that anyone can read: summary, charts, every result explained |
| `valuations_asof.csv` | Excel | Every bond: price, 80/90/95% intervals, yield, spread breakdown, reliability grade, stress results |
| `metrics.json` | text editor | Every number in the report, machine-readable |
| `test_predictions.csv`, `calibration_curve.csv`, `daily_coverage.csv` | Excel | Raw out-of-sample evidence |

### More commands

| Command | What it does |
|---|---|
| `make test` | Runs all **93 tests** (unit, property-based, edge-case, adversarial, integration) inside the container |
| `make calm` | Control run without a market crash, where every assumption holds |
| `make scale` | **10× workload**: about 5,600 bonds and 92,000 trades |
| `python -m illiquid_val run --seed 7` | A completely different simulated market (an out-of-sample check) |
| `python -m illiquid_val run --data-dir my_data/` | **Your own data**; see [Bring your own data](#bring-your-own-data) |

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

## Results at a glance

<p align="center"><img src="docs/img/report-summary.png" width="760" alt="Report summary page"></p>

> ⚠️ **Honest disclosure:** all results below come from a **simulated** bond market (seed 42), because public tick data for illiquid Indian corporate bonds is not freely available. The simulator knows each bond's *true* fair value, so the engine can be scored against the truth, which no real dataset allows. The same code runs unchanged on real files (`--data-dir`). Synthetic and real results should never be mixed.

### 1. Are the prediction intervals honest?

On **2,059 unseen test trades** (2024-10-03 → 2024-12-27):

| Stated level | Standard bell-curve method | **This engine** | Statistical range |
|---|---|---|---|
| 80% | 78.6% | **79.7%** | 77.9% – 81.4% |
| 90% | 83.7% | **89.5%** | 88.1% – 90.7% |
| 95% | 86.4% | **93.7%** | 92.6% – 94.7% |

### 2. Do they stay honest for illiquid bonds? (the heart of the problem)

<p align="center"><img src="docs/img/coverage-by-tier.png" width="680" alt="Coverage by liquidity tier"></p>

The bell-curve method uses one width for every bond, so it falls to **77%** on stale bonds, exactly where the risk is. The engine widens its intervals for illiquid bonds and stays at **88–90% in every liquidity tier**.

### 3. Do they survive a market crash?

<p align="center"><img src="docs/img/rolling-coverage.png" width="700" alt="Rolling coverage through a market shock"></p>

When the simulated crash hits (shaded), fixed intervals collapse to **52%** coverage. The engine's self-correcting intervals dip to **71%** and **recover within days, with no retraining**.

### 4. Are the prices accurate?

| Method | Error vs next trade | Error vs **true fair value** |
|---|---|---|
| **This engine** | **46.4 bp** | **1.04** price points |
| Peer-group pricing only | 58.4 bp | 1.44 |
| Reusing the last traded price | 65.7 bp | 1.66 |

The engine is **29% more accurate** than the last-traded-price method against trades, and **37% more accurate** against true value. For bonds that have not traded for 1–3 months, the error halves (50.8 vs 108.5 bp).

### 5. Robust beyond one run

| Check | Result |
|---|---|
| Calm market (no crash) | 79.4 / 89.9 / **95.2%**: on target at every level |
| 10× bigger universe (5.6k bonds) | 79.8 / 89.3 / 93.6%, in 81 s |
| Unseen markets (seeds 1, 2, 3) | 90% coverage 88.9–89.4% |
| Bad input rows | 8 quarantined with a reason; the run never crashes |
| No interval ever infinite | 0 unbounded intervals |

---

## How it works

### Architecture

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        B["bonds.csv<br/>term sheets"]
        T["trades.csv<br/>sparse, noisy prints"]
        C["govt_curve.csv<br/>risk-free yields"]
    end

    subgraph DATA["1 · Data layer  (data/, curves/, pricing/)"]
        N["Normalise and validate<br/>aliases, units, ratings, dates"]
        Q["Quarantine<br/>bad rows, with reasons"]
        NSS["NSS zero curve<br/>fitted daily"]
        Z["Z-spread solver<br/>price to spread"]
    end

    subgraph FEAT["2 · Point-in-time features  (features/)"]
        M["Peer matrix model<br/>rating x sector x tenor"]
        R["Bond and issuer memory<br/>last premium over peers"]
        F["Fat-finger filter<br/>hold, then confirm"]
    end

    subgraph MODEL["3 · Model  (models/)"]
        G["Quantile GBMs<br/>q05 / q50 / q95<br/>on spread minus anchor"]
    end

    subgraph UNC["4 · Uncertainty  (uncertainty/)"]
        CQR["Mondrian conformal<br/>per tier x rating band"]
        OT["Online quantile tracking<br/>daily self-correction"]
    end

    subgraph OUT["5 · Outputs  (evaluation/)"]
        P["Spread to price<br/>monotone, exact coverage"]
        V["valuations_asof.csv<br/>price, 80/90/95% intervals,<br/>breakdown, grade, stress"]
        H["report.html<br/>18-section validation"]
        J["metrics.json"]
    end

    B --> N
    T --> N
    C --> NSS
    N --> Q
    N --> Z
    NSS --> Z
    Z --> F
    F --> M
    F --> R
    M --> G
    R --> G
    G --> CQR
    CQR --> OT
    OT --> P
    P --> V
    P --> H
    P --> J
```

**Strict time order:** warm-up → train → calibration → test, with the test replayed one day at a time. Features for day *t* use only data from before *t*, and each day's intervals are published before that day's trades are revealed.

### Pipeline at a glance

```
 bonds.csv ─┐                                                                         ┌─► fair price
 trades.csv ├─► ① Clean & convert ─► ② Learn from peers ─► ③ Predict ─► ④ Calibrate ─┼─► 80/90/95% intervals
 curve.csv ─┘    quarantine bad rows   rating×sector×tenor   3 quantile    conformal    ├─► spread breakdown
                 price → Z-spread      + bond's own history  models        + online     ├─► reliability grade
                                       (no look-ahead)                     correction   └─► stress tests
```

1. **Clean and convert.** Every term sheet is validated, and bad rows are quarantined with a reason. Each trade price is converted to a **Z-spread**: the extra yield over the government curve (a Nelson–Siegel–Svensson curve fitted each day). Six day-count conventions, coupon schedules, stubs, ex-coupon and zero-coupon bonds are all supported.
2. **Learn from peers.** Bonds with the same rating, sector and maturity behave alike, so a robust regression gives a **peer credit level** for every bond, even one that never traded. Each bond's persistent premium over its peers is carried forward from its own last trades. A **fat-finger filter** holds suspicious prints until a second trade confirms them.
3. **Predict.** Gradient-boosted quantile models learn the **liquidity and staleness adjustment** on top: days since last trade, trading frequency, and market moves since then.
4. **Calibrate.** **Conformal prediction** sets each interval's width from held-out errors, separately for every liquidity tier × rating band. An **online correction** then widens or narrows the intervals each day from the previous day's misses, which keeps them honest through a crash.
5. **Convert back to price.** Price falls strictly as spread rises, so a spread interval converts to a price interval with **exactly the same coverage**.

**The maths, in one line each:**

- **Pricing:** P<sub>dirty</sub> = Σ CF<sub>i</sub> · e<sup>−(z(t<sub>i</sub>) + s) · t<sub>i</sub></sup>
- **Spread decomposition:** s = peer credit level + bond/issuer premium + model adjustment
- **Conformal guarantee:** P(next trade ∈ interval) ≥ 1 − α, if calibration and test trades are exchangeable
- **Online correction:** q ← q + η · (miss rate − α), each day. The long-run miss rate converges to α, with no assumption about the error distribution

---

## How this meets the Yubi brief

### The problem statement

| Problem 2 asks for… | Delivered | Evidence |
|---|---|---|
| Price **non-actively traded** instruments | ✅ All 475 live bonds valued, including **74 dark** (90+ days without a trade) and **33 never traded** | `valuations_asof.csv` |
| **Point estimates** | ✅ Fair clean price, yield, Z-spread, DV01 | 29% / 37% more accurate than the last-trade method |
| **Confidence metrics** | ✅ 80/90/95% prediction intervals in price and spread, half-widths, a reliability grade, and the tier's out-of-sample hit rate | report §6–§7, §13 |
| **Rigorous, mathematically sound** | ✅ Conformal prediction (finite-sample guarantee) + online quantile tracking (long-run bound). Assumptions and scope are stated explicitly | report §4, [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) |

### The submission mandates

| Mandate | How it is met |
|---|---|
| **One-command run, under 3 minutes** | `make run` (or `sh run.sh`). About 1 minute on CI, including the Docker build, the run and all tests |
| **Strict dependency pinning** | Base image pinned by digest; all 18 Python packages pinned by **version + sha256** and installed with `--require-hashes` |
| **Invariant tests** | 93 tests: interval nesting (lo ≤ point ≤ hi), price↔spread agreement, round-trip pricing to 1e-8 bp, conformal coverage under adversarial models, bit-identical determinism, **no look-ahead** (rewriting future prices leaves past features unchanged) |
| **No hardcoding** | Every number is computed at run time. Results are checked on **out-of-sample** trades, a **stress** crash, **adversarial** inputs (garbage rows, fat-fingers, foreign file formats), unseen seeds and a 10× workload |
| **Repository layout** | `README.md`, `SUBMISSION.md` (8 sections, ≤ 800 words), `Dockerfile` + `requirements.lock`, `src/`, `tests/` |
| **Code freeze** | Final commit made before Sunday 5:00 PM IST |

### The judging rubric

| Criterion | Where to look |
|---|---|
| **Correctness (35%)** | 93 passing tests, including Hypothesis property tests of the guarantees; zero price/spread mismatches; out-of-sample coverage tables |
| **Engineering (25%)** | Modular package, hash-pinned Docker image, non-root container, CI on every push, input normalisation, quarantine instead of crashes |
| **Performance and quantitative depth (20%)** | About 240k prices/s; about 3 ms per single-bond valuation; 10× scale in 81 s; 7 online-calibration variants benchmarked on coverage, width and interval score |
| **Defence (20%)** | [docs/DEFENSE.md](docs/DEFENSE.md) (hard questions with answers), [docs/ABLATIONS.md](docs/ABLATIONS.md) (how each default was chosen) |

---

## What makes it trustworthy: limits are reported, not hidden

The report tests its own weak spots and publishes them:

- **Prediction intervals, not confidence intervals.** Coverage is *marginal*: 90% of trades in a group fall inside. It is **not** a promise about any single bond.
- **Two targets.** The engine is scored against the observed trade *and* against the true fair value, because a trade price includes bid/ask noise.
- **Bias, explained.** The mean error of +18.5 bp is a crash-tail effect: the median is +1.8 bp. A correction learned out of sample gave no improvement, so none is applied.
- **The weakest subgroup is named.** BBB bonds reach 86.5% at 90%. Calibrating per rating band raised this from about 78–82% across four test markets ([ablation](docs/ABLATIONS.md)).
- **Liquidity premium with statistics.** Bootstrap confidence intervals and p-values. Raw tier premiums are not significant. Comparing bonds of the same issuer shows a steady rise (+3 / +5 / +15 bp).
- **Bad-print filter, both stages reported.** The detector catches 82% of fat-fingers at 27% precision. That is a deliberate choice: a false alarm only *delays* a genuine print (0.6% of trades), while a missed one corrupts the model.
- **Stress tests by full revaluation.** ±25/50/100/200 bp shocks, one- and two-notch downgrades, and a liquidity drought. Duration and convexity are shown as diagnostics.

Full list: [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md).

---

## Bring your own data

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

## Repository map

```
├── src/illiquid_val/
│   ├── conventions/    day counts, coupon schedules, business-day rules
│   ├── instruments/    bond term sheet + validation
│   ├── curves/         Nelson–Siegel–Svensson curve fit
│   ├── pricing/        cash flows; vectorised price ⇄ spread ⇄ yield solvers
│   ├── data/           CSV loading, normalisation, quarantine, market simulator
│   ├── features/       point-in-time replay, peer model, fat-finger filter
│   ├── models/         quantile gradient boosting + fast compiled trees
│   ├── uncertainty/    conformal prediction, Mondrian groups, online tracking
│   ├── evaluation/     metrics, diagnostics, benchmarks, HTML report
│   ├── pipeline.py     the strict time-ordered protocol
│   └── cli.py          command line
├── tests/              unit · property (Hypothesis) · edge · adversarial · integration
├── docs/               ASSUMPTIONS · ABLATIONS · DEFENSE · report images
├── Dockerfile          pinned base image, non-root user
├── requirements.lock   18 packages, version + sha256 pinned
├── Makefile, run.sh    one-command entry points
├── .github/workflows/  CI: build + timed run + tests on every push
└── SUBMISSION.md       the 8-section technical write-up
```

## Reproducibility

- **Same input, same output, bit for bit.** Every random generator is seeded, and a test asserts that two runs are identical.
- **Same environment everywhere.** The Docker base image is pinned by digest, and every package by hash.
- **Checked automatically.** Every push is rebuilt and re-run from scratch on a clean Ubuntu machine ([CI](.github/workflows/ci.yml)).

---

<div align="center">

**[Technical write-up](SUBMISSION.md)** · **[Assumptions & limits](docs/ASSUMPTIONS.md)** · **[Design ablations](docs/ABLATIONS.md)** · **[Defence notes](docs/DEFENSE.md)**

</div>
