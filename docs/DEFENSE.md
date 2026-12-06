# Defense Prep: Likely Questions and Crisp Answers

## The 60-second pitch
"Illiquid bonds have no price to observe, so the question is what the price would be, and how sure we are. I predict the **credit spread**, not the price. A robust matrix model prices bonds that never trade. Residual memory carries each bond's last known deviation from the matrix forward in time. Gradient-boosted quantile models learn the correction on top of that. For uncertainty I use conformal prediction. It gives a finite-sample marginal coverage guarantee per liquidity tier × rating band, assuming exchangeability but no error distribution, and an online quantile tracker keeps it calibrated through regime shifts. Price is strictly monotone in spread, so the spread interval converts into a price interval with *exactly* the same coverage. It runs in under 30 seconds and has 93 tests, including Hypothesis property tests of the guarantees themselves."

## Hard questions

**Why predict spread and not price?**
Spread is roughly stationary across bonds and over time, while price depends on coupon, tenor and the rates curve. Rates risk is handled by the NSS risk-free curve, which is observable every day, so the model only has to learn the *credit* component. The price comes out of a deterministic, tested transform.

**Why the residual target (spread − anchor)?**
Tree ensembles cannot extrapolate. In a stress widening beyond anything in training, a model predicting spread levels caps out at the largest level it has seen. The anchor (matrix plus residual memory) moves with the market, and the trees learn a correction that stays stationary.

**What exactly is guaranteed?**
1. Split CQR: P(y ∈ C(x)) ≥ 1−α, assuming the calibration and test points are exchangeable.
2. Mondrian: the same bound holds *within each calibration group* (liquidity tier × rating band; thin cells fall back to the tier). It is marginal over trades in the group, never a per-bond probability. These are prediction intervals for the next trade, not parameter confidence intervals.
3. Quantile tracking: |average miscoverage − α| ≤ (B+η)/(ηT) for *any* sequence of outcomes. There is no exchangeability assumption, and the bound is in days.
4. The price mapping is exact: y ∈ [s_lo, s_hi] ⇔ P(y) ∈ [P(s_hi), P(s_lo)]. The integration test asserts zero disagreements.

**Your 95% coverage was 93.7%. Isn't that a failure?**
The test window contains a severe, rating-dependent shock that never appears in calibration. Static CQR drops to 86% and a Gaussian band to 86%, while online tracking reaches 93.7%. A 95% interval is set by the few largest calibration errors, so it is the hardest level to estimate. A larger tracking step (lr = 4) reaches 94.8% for about 25% more width; the report's Section 9 shows the trade-off rather than picking from the test set. The guarantee for the tracker is *long-run*: it learns only from revealed errors, so it lags a jump by a few days. In the calm control run, every level is within its Wilson confidence interval. I report it honestly rather than tuning it away.

**Why not ACI?**
I implemented ACI as well. It moves the *level*, so it can only choose among calibration scores it has already seen. In a big shock it pushes the level toward 1, and the threshold becomes infinite: up to 26% of 95% intervals were unbounded. Quantile tracking moves the *threshold* and is never unbounded. Its coverage was equal or better, and its worst 10-day window was better. The `online="aci"` setting keeps ACI available as an ablation.

**Fat-finger prints?**
A print is quarantined when it deviates from its expected level by more than a tolerance. That tolerance is max(75bp, 4×matrix scale), widened by √(time since the last trade). Before testing, I subtract the day's systemic move per rating band, because a shock moves the whole cross-section while a fat-finger hits one bond. A second print confirming the move within 10 days promotes it. Flagged prints are excluded from *training and state*, but *kept* for calibration and evaluation, so the reported coverage reflects dirty real-world data.

**How do you avoid look-ahead?**
The replay architecture emits features for day t before ingesting day t. `test_no_look_ahead_future_trades_do_not_change_past_features` rewrites every future price and asserts that all past features are bit-identical.

**Hardcoding or overfitting?**
There are no lookup tables. Real-world file shapes (ISIN columns, percent coupons, `CRISIL AA+ (CE)`, `Semi-Annual`, `06-Dec-2030`) are normalised and logged. Everything is learned from whichever CSVs are passed in. Tests run three unseen seeds plus custom regimes. `--data-dir` accepts any data that follows the schema.

**Latency?**
Single-bond valuation takes about 4ms at p50. scikit-learn makes one Python call per tree (750 trees), which cost about 28ms. Compiling the trees into flat arrays and advancing every tree one depth level per numpy step removed that overhead, and parity is checked to 1e-9. Batches dispatch to scikit-learn's multithreaded Cython implementation, which is faster for bulk work.

## Adapting live (likely "modified constraint" prompts)
| Prompt | Change |
|---|---|
| "Use T+1 settlement" | In `PricingContext.build`, pass `settle_ord + business-day offset`. Accrued and flows follow automatically. |
| "Add a holiday calendar" | `generate_schedule(..., holidays=...)`. The `adjust()` function already supports it. |
| "Make intervals conditional on rating, not liquidity" | Pass `rating_ord // 3` as the Mondrian `groups`. That's a one-line change in `pipeline.py`. |
| "Faster reaction to shocks" | `PipelineConfig(qt_lr=3.0)` (default 2.0, chosen by ablation: 1.0→2.0 lifted 95% coverage .923→.934 with calm widths unchanged). This trades width for responsiveness, and the bound tightens with larger η·T. |
| "99% intervals" | `PipelineConfig(levels=(0.8, 0.9, 0.95, 0.99))`. Nesting is enforced automatically. |
| "Issuer default / rating change" | A downgrade changes `rating_ord`. The matrix reprices the bond immediately, and residual memory decays. |

**Your mean bias is +18.5 bp. Isn't the model systematically wrong?**
Error is actual − predicted, so positive means spreads were predicted too tight. The median error is +1.8 bp, and dropping the largest 5% of misses gives +0.7 bp. Stressed days are 23% of test trades but 54% of the error sum: when spreads gap wider, any model trained on the past lags for a few days. A correction learned on the calibration window would be +0.3 bp and does not reduce test error, so none is applied.

**Which subgroup is worst?**
BBB, at about 87% for the 90% interval. The shock widens lower-rated spreads most. Calibrating per tier × rating band raised BBB from 0.78–0.82 to 0.87–0.88 on four independent seeds (docs/ABLATIONS.md). The remaining gap is disclosed in red in the report.

**Is the liquidity premium real?**
Raw tier premiums are not statistically significant (bond-level cluster bootstrap), and T3 is slightly negative. Comparing each bond only with the same issuer's actively traded bonds gives a monotone +3 / +5 / +15 bp. The raw comparison mixes in issuer selection. The engine expresses illiquidity mainly as wider intervals, not a forced premium.

**Your fat-finger precision is only 27%.**
The detector deliberately favours recall (82%). A missed bad print corrupts every later valuation of that bond; a false alarm only holds one genuine print until a second trade confirms it. Held genuine prints are 0.6% of all trades, and every print still counts in accuracy and coverage.

**Is any of this proven on real bonds?**
No. The headline numbers come from a simulated market, which is the only setting where the true fair value is known. The report says so on page one. The loader already normalises real-world file formats, and the next milestone is a real-data backtest under the same chronology, reported separately.
