"""End-to-end invariants, determinism and out-of-sample generalisation."""

import numpy as np
import pandas as pd
import pytest

from illiquid_val.cli import main
from illiquid_val.pipeline import run_pipeline

from ..conftest import FAST, make_market

LEVELS = ("80", "90", "95")


def test_output_invariants(small_result):
    te, v = small_result.test, small_result.valuations
    for frame, lo_p, hi_p in ((te, "online_lo_", "online_hi_"), (te, "s_lo_", "s_hi_"), (v, "spread_lo_", "spread_hi_")):
        point = frame["pred_spread_bps"] if "pred_spread_bps" in frame else frame["fair_spread_bps"]
        prev_lo, prev_hi = point, point
        for k in LEVELS:
            lo, hi = frame[lo_p + k], frame[hi_p + k]
            assert (lo <= point + 1e-6).all() and (point <= hi + 1e-6).all()  # point inside
            assert (lo <= prev_lo + 1e-6).all() and (hi >= prev_hi - 1e-6).all()  # nested
            prev_lo, prev_hi = lo, hi
    for k in LEVELS:
        assert (v[f"price_lo_{k}"] <= v.fair_clean_price + 1e-6).all()
        assert (v.fair_clean_price <= v[f"price_hi_{k}"] + 1e-6).all()
        assert (v[f"price_lo_{k}"] >= 0).all()
        # monotone mapping: price-space and spread-space coverage agree on every single trade
        assert small_result.metrics["intervals"][k]["price_vs_spread_disagreements"] == 0
    assert v.bond_id.is_unique


def test_no_matured_or_unissued_bond_valued(small_market, small_result):
    market, _ = small_market
    asof = market.dates[-1]
    for bid in small_result.valuations.bond_id:
        b = market.bonds[market.bond_index[bid]]
        assert b.issue_date <= asof < b.maturity


def test_deterministic_bit_identical(small_market, small_result):
    market, _ = small_market
    r2 = run_pipeline(market, FAST)
    pd.testing.assert_frame_equal(small_result.valuations, r2.valuations)
    pd.testing.assert_frame_equal(small_result.test, r2.test)


@pytest.mark.parametrize("seed", [101, 202, 303])
def test_out_of_sample_seeds_calibrated_when_exchangeable(seed):
    """Fresh universes never seen during development; calm regime => conformal guarantee applies."""
    market, _ = make_market(seed=seed, n_issuers=90, n_days=180, stress_events=())
    r = run_pipeline(market, FAST)
    for k, lv in (("80", 0.8), ("90", 0.9), ("95", 0.95)):
        cov = r.metrics["intervals"][k]["static_mondrian_cqr"]["coverage"]
        n = r.metrics["splits"]["n_test"]
        tol = 3 * np.sqrt(lv * (1 - lv) / n) + 0.02
        assert lv - tol <= cov <= lv + tol + 0.03, (k, cov)
    pm = r.metrics["point_bps_vs_trade_spread"]
    assert pm["model_cqr_median"]["mae"] < pm["baseline_matrix_only"]["mae"]


def test_cli_end_to_end(tmp_path):
    rc = main(["run", "--out", str(tmp_path), "--no-bench", "--scale", "0.4", "--seed", "5"])
    assert rc == 0
    for f in ("metrics.json", "valuations_asof.csv", "report.html", "test_predictions.csv", "calibration_curve.csv"):
        assert (tmp_path / f).stat().st_size > 0


def test_cli_rejects_missing_data_dir(tmp_path):
    assert main(["run", "--data-dir", str(tmp_path / "nope"), "--out", str(tmp_path)]) == 2


def test_explainability_decomposition_sums_to_fair_spread(small_result):
    v = small_result.valuations
    parts = v.peer_credit_spread_bps + v.bond_specific_premium_bps + v.model_adjustment_bps
    assert (parts - v.fair_spread_bps).abs().max() < 0.05


def test_stress_scenarios_have_correct_sign_and_order(small_result):
    v = small_result.valuations
    assert (v.stress_up100bp_pct <= v.stress_up50bp_pct + 1e-9).all()
    assert (v.stress_up50bp_pct <= 0).all() and (v.stress_down100bp_pct >= 0).all()
    assert (v.downgrade1_spread_impact_bps >= 0).all() and (v.stress_downgrade1_pct <= 1e-9).all()
    # convexity: a fall in rates gains more than an equal rise loses
    assert (v.stress_down100bp_pct + v.stress_up100bp_pct >= -1e-6).all()


def test_fair_value_objective_and_split_dates_reported(small_result):
    m = small_result.metrics
    fv = m["point_price_pts_vs_latent_fair_value"]
    assert fv["model"]["mae"] < fv["baseline_stale_last_trade"]["mae"]
    sd = m["split_dates"]
    assert sd["warmup"][1] < sd["train"][0] <= sd["train"][1] < sd["calibration"][0] <= sd["calibration"][1] < sd["test"][0]
    det = m["outlier_detection"]
    assert det["suspicious_released_as_genuine"] + det["suspicious_never_confirmed"] <= det["flagged_prints"] + det["suspicious_released_as_genuine"]


def test_full_stress_grid_is_monotone_and_convex(small_result):
    v = small_result.valuations
    ups = [v[f"stress_up{k}bp_pct"] for k in (25, 50, 100, 200)]
    downs = [v[f"stress_down{k}bp_pct"] for k in (25, 50, 100, 200)]
    for a, b in zip(ups, ups[1:]):
        assert (b <= a + 1e-9).all()
    for a, b in zip(downs, downs[1:]):
        assert (b >= a - 1e-9).all()
    assert (v.eff_duration > 0).all() and (v.eff_convexity > 0).all()
    assert (v.downgrade2_spread_impact_bps >= v.downgrade1_spread_impact_bps - 1e-9).all() or \
        (v.stress_downgrade2_pct <= 1e-9).all()
    assert v.stress_liquidity_pct.notna().all()


def test_diagnostics_are_complete_and_honest(small_result):
    d = small_result.metrics["diagnostics"]
    bench = d["online_method_benchmark"]
    qt = [k for k in bench if k.startswith("Quantile tracking")]
    assert qt and all(bench[k][lv]["unbounded_frac"] == 0 for k in qt for lv in bench[k])
    assert set(d["by_group"]) == {"Liquidity tier", "Rating band", "Sector", "Maturity", "Market regime"}
    n_test = small_result.metrics["splits"]["n_test"]
    for g, rows in d["by_group"].items():
        assert sum(r["n"] for r in rows.values()) == n_test, g
    for t, r in d["liquidity_premium"].items():
        if "ci95_bps" in r:
            assert r["ci95_bps"][0] <= r["ci95_bps"][1] and 0 <= r["p_value_bootstrap"] <= 1
    assert d["bias_correction_experiment"]["applied"] is False


def test_reliability_score_is_bounded_and_graded(small_result):
    v = small_result.valuations
    assert v.reliability_score.between(0, 100).all()
    assert set(v.reliability_grade) <= set("ABCD")
    s = v.reliability_score
    g = v.reliability_grade
    assert (s[g == "A"] >= 75).all() and (s[g == "D"] < 35).all()
