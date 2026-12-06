**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Dipsita Rout
**Institution & Roll Identifier:** VIT Chennai | 23BAI1234
**GitHub Repository Link:** https://github.com/dipsitarout/yubi-challenge-dipsitarout
**Target Commit Hash:** `4e5ccaba6a6cf47139b125732d7960d9f4cbeb97`

## 1. Problem Definition
Most corporate bonds rarely trade yet are marked daily. The task is to infer fair prices from sparse, noisy, sometimes erroneous prints, with prediction intervals calibrated per liquidity bucket (guaranteed under exchangeability) and kept calibrated through regime shifts.

## 2. Solution Approach with Use Case
A desk supplies `bonds.csv`, `trades.csv` and `govt_curve.csv` and runs one command. For every live bond it receives a fair price, yield, spread, DV01, 80/90/95% prediction intervals, a spread decomposition, stress results and a reliability grade, plus a quarantine report.
- **Spread, not price:** rates come from an observable curve, so the model learns only credit. *Cost:* a property-tested solver.
- **Conformal, not Bayesian:** coverage ≥ target under exchangeability, with no distributional assumption. *Cost:* coverage is marginal per group, not per bond.
- **Quantile tracking, not ACI:** under stress, ACI left up to 26% of 95% intervals unbounded; tracking left none.

## 3. User Interface Design
CLI summary; `report.html` (18-section validation report: provenance, methodology, guarantees, conditional coverage, bias, liquidity premium, stress tests, bond search); CSV/JSON outputs.

## 4. System Architecture & Technical Approach
- **Pricing:** dirty = Σ CFᵢ·e^{−(z(tᵢ)+s)tᵢ}, with z a Nelson-Siegel-Svensson curve fitted deterministically each day. Six day-counts, stubs, EOM, Modified Following, ex-coupon and cumulative bonds. Inversion: a vectorised safeguarded Newton solver.
- **Features:** a point-in-time replay. A Huber-IRLS ridge "matrix" (spread on rating, sector and tenor) plus bond and issuer residual memory forms the anchor.
- **Model:** gradient-boosted quantile models (q05/q50/q95) on `spread − anchor`. The target is shift-invariant, so trees never extrapolate levels. Trees are compiled into flat arrays for single-bond latency.
- **Uncertainty:** Mondrian CQR per liquidity tier × rating band, falling back to tier (threshold = ⌈(n+1)(1−α)⌉-th score), then online tracking, q ← q + η(err−α), per group per day. Price is strictly decreasing in spread, so price bands inherit coverage exactly.

## 5. Invariants, Concurrency & Edge Conditions
93 tests, including Hypothesis property tests, guarantee:
- lo ≤ point ≤ hi, and intervals are nested.
- Price-space and spread-space coverage disagree on zero rows.
- No look-ahead: rewriting future prices leaves past features bit-identical.
- Output is bit-deterministic.
- Price round-trips to within 1e-8bp.
- CQR covers on adversarially miscalibrated models.
- The tracker satisfies |err̄−α| ≤ (B+η)/(ηT) under adversarial switches.

Edge cases: foreign file formats; one day to maturity; settlement on the final payment date; negative rates; zero-coupon and cumulative bonds; garbage rows; fat-finger prints; never-traded bonds.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Windows 11, Python 3.12. Seed-42 **synthetic** market (labelled; real files via `--data-dir`), 2024-01-01 to 2024-12-27, test from 2024-10-03: 560 bonds, 260 days, 9.4k prints, 5% never trade, a stress shock inside the test window, 0.4% fat-finger prints. The split is strictly by time.

| Test coverage (n=2059) | 80% | 90% | 95% |
|---|---|---|---|
| Gaussian baseline | .786 | .837 | .864 |
| Static Mondrian CQR | .728 | .813 | .863 |
| **Online tracking** | **.797** | **.895** | **.937** |
| Calm control (online) | .794 | .899 | .952 |

- **Per-tier coverage at 90%:** 0.88–0.90 with online tracking, while the Gaussian baseline falls to 0.77 on stale bonds.
- **Worst 10-day window:** 0.52 static vs 0.71 online.
- **MAE vs trades:** 46.4bp vs 65.6bp for stale last-trade (stale bonds: 50.8 vs 108.5bp). **vs simulator fair value:** 1.04 vs 1.66 price points.
- **Speed:** 244k prices/s; single-bond valuation 2.7ms p50; end-to-end about 25s.
- **Unseen seeds 1/2/3:** 90% coverage 0.889–0.894.
- **Diagnostics:** mean bias +18.5bp is a shock tail (median +1.8bp); BBB is the weakest subgroup (0.87 at 90%), disclosed.

## 7. Trade-Off Analysis & Scalability Limits
**Trade-offs:**
- Tracking lags abrupt shocks by days (95% reaches 0.937), in exchange for always-finite bands.
- Flagged prints are held from training, kept in evaluation.

**At 10×** (5.6k bonds, 92k prints): 81s, with coverage preserved (.798/.893/.936).
- **Bottlenecks:** Python loops in cash-flow assembly and feature replay; GBM fitting.
- **Remediation:** vectorised flow tables; issuer-partitioned replay; GBM warm-starts.

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Claude Opus 5.5) for code and test drafting; every choice validated empirically.
1. **Cumulative-bond accrual bug.** The generated code accrued coupons over the *entire life* of single-payment bonds, producing negative clean prices. *Diagnosis:* 8 unexpected quarantines from one cumulative bond. *Fix:* dirty-price basis (accrued = 0), plus regression test.
2. **Volume-dependent controller.** The tracker stepped once per *observation*, so at 10× volume one stress day applied hundreds of steps and inflated widths about 9×. *Diagnosis:* the 10× benchmark. *Fix:* one step per tier per day on the batch miss rate, verified at 1× and 10×.
