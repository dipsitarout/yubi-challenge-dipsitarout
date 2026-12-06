# Model validation

All figures are from the seed-42 **simulated** market unless stated, recomputed on every run (`out/metrics.json`). Synthetic and real-data results must never be pooled.

## Protocol

- **Strict chronology:** warm-up, train, calibration, then a test window streamed day by day. Intervals are published before each day's trades are revealed.
- **No look-ahead:** `test_no_look_ahead_future_trades_do_not_change_past_features` rewrites every future price and asserts that past features are bit-identical.
- **Two targets:** the observed trade (noisy: bid/ask, size, dealer) and the simulator's latent true fair value.

## Point accuracy (2,059 test trades)

![Pricing accuracy](images/pricing_accuracy.png)

| Method | MAE vs trade (bp) | MAE vs fair value (price pts) |
|---|---|---|
| **This engine** | **46.4** | **1.04** |
| Peer level + last premium | 54.5 | n/a |
| Peer-group only | 58.4 | 1.44 |
| Last traded price | 65.6 | 1.66 |

By tier, the gain is largest where it matters. On T3 (idle 31–90 days) the error is 50.8 bp vs 108.5 bp. On T1 (active) the last trade is already near current value and the engine roughly matches it (29.8 vs 28.6 bp).

## Interval coverage

![Coverage](images/prediction_coverage.png)

| Level | Observed | 95% range of estimate | Interval score |
|---|---|---|---|
| 80% | 79.7% | 77.9 – 81.4% | 278 |
| 90% | 89.5% | 88.1 – 90.7% | 399 |
| 95% | 93.7% | 92.6 – 94.7% | 611 |

Coverage is also reported by liquidity tier, rating band, sector, maturity and market regime in report §7–§8.

## Robustness

| Scenario | 80 / 90 / 95% coverage | Notes |
|---|---|---|
| Seed 42 with crash (headline) | 79.7 / 89.5 / 93.7 | worst 10-day window at 90%: 70.8% (static: 51.7%) |
| No-crash control (`make calm`) | 79.4 / 89.9 / 95.2 | exchangeability holds; on target |
| 10× universe (`make scale`) | 79.8 / 89.3 / 93.6 | 5,577 bonds, about 92k trades, 81 s |
| Unseen seeds 1, 2, 3 | 90%: 88.9 – 89.4 | same defaults, no re-tuning |

## Bias diagnostics

The error is actual − predicted. The mean is +18.5 bp, but the median is +1.8 bp. Excluding the largest 5% of misses gives +0.7 bp, and stressed days produce 54% of the total error. It is a crash-tail effect, not a systematic offset. A correction learned on the calibration window (+0.3 bp) did not reduce test error, so none is applied.

## Adversarial and edge cases (tested)

- **Bad input rows:** garbage, duplicate ids, unknown bonds, impossible prices and dates outside a bond's life are all quarantined with a reason.
- **Fat-finger prints:** caught and held (82% recall). Genuine prints held by mistake are 0.6% of trades.
- **Real-world file formats:** six foreign-format variants load identically.
- **Hard-to-price instruments:** never-traded bonds get finite intervals. Zero-coupon, cumulative, one-day-to-maturity and leap-day cases, plus negative rates, price correctly.
- **Statistical guarantees:** Hypothesis property tests check conformal coverage on adversarially miscalibrated models and the tracker's long-run bound under adversarial sequences.

## Stress testing

Every bond is **fully repriced** under each scenario (average clean-price change):

| Scenario | Average |
|---|---|
| +100 bp parallel | −3.29% |
| −100 bp parallel | +3.52% |
| +200 bp parallel | −6.36% |
| One-notch downgrade | −2.10% |
| Two-notch downgrade | −3.86% |
| Liquidity drought (+90 days without trading) | −0.04% price, much wider intervals |

The illiquidity premium is reported with bond-level cluster-bootstrap confidence intervals. Raw tier premiums are not statistically significant; the same-issuer comparison gives +3 / +5 / +15 bp for T2 / T3 / T4.
