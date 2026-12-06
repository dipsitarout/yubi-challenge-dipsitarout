"""Adversarial inputs: fat fingers, garbage rows, look-ahead, regime shifts, unseen bonds."""

import numpy as np
import pandas as pd

from illiquid_val.data.io import build_market
from illiquid_val.features.builder import build_features
from illiquid_val.pipeline import run_pipeline

from ..conftest import FAST, make_market


def test_no_look_ahead_future_trades_do_not_change_past_features(small_market):
    market, f = small_market
    feats, _, _ = build_features(market)
    cut = int(market.trades.day_idx.max() * 0.6)
    cut_date = market.dates[cut].isoformat()
    tr = f["trades"].copy()
    future = tr["date"] >= cut_date
    tr.loc[future, "clean_price"] = tr.loc[future, "clean_price"] * 0.9  # rewrite the future
    m2 = build_market(f["bonds"], tr, f["govt_curve"])
    feats2, _, _ = build_features(m2)
    a = feats[feats.day_idx < cut].reset_index(drop=True)
    b = feats2[feats2.day_idx < cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_fat_finger_print_barely_moves_valuation(small_market):
    market, f = small_market
    tr = f["trades"]
    last = market.dates[-1].isoformat()
    # pick the most traded bond and inject a keying error (price typed 25% too low) on the last day
    counts = market.trades.bond_idx.value_counts()
    b = market.bonds[int(counts.index[0])].bond_id
    clean = tr[(tr.bond_id == b)].clean_price.iloc[-1]
    bad = pd.DataFrame([dict(trade_id="FF1", date=last, bond_id=b, clean_price=round(clean * 0.75, 4), size_cr=0.5)])
    base_feats = build_features(market)[1]
    m2 = build_market(f["bonds"], pd.concat([tr, bad]), f["govt_curve"])
    feats2, snap2, _ = build_features(m2)
    i = market.bond_index[b]
    a0 = base_feats.set_index("bond_idx").loc[i, "anchor"]
    a1 = snap2.set_index("bond_idx").loc[i, "anchor"]
    assert abs(a1 - a0) < 15.0  # bps; accepting the print would move it by hundreds of bp
    assert bool(feats2.set_index("trade_id").loc["FF1", "flagged_outlier"])


def test_garbage_rows_are_quarantined():
    rng = np.random.default_rng(5)
    market, f = make_market(seed=3, n_issuers=30, n_days=60)
    tr = f["trades"].copy()
    junk = tr.sample(40, random_state=1).copy()
    junk["trade_id"] = [f"J{k}" for k in range(40)]
    junk.loc[junk.index[:10], "clean_price"] = "abc"
    junk.loc[junk.index[10:20], "date"] = "not-a-date"
    junk.loc[junk.index[20:30], "bond_id"] = "???"
    junk.loc[junk.index[30:40], "clean_price"] = rng.uniform(-1e9, 0, 10)
    m = build_market(f["bonds"], pd.concat([tr, junk]), f["govt_curve"])
    rej = m.quality["rejections"]
    assert sum(rej.values()) >= 40
    assert not m.trades.trade_id.str.startswith("J").any()


def test_never_traded_bond_gets_finite_interval(small_result):
    v = small_result.valuations
    dark = v[v.days_since_last_trade.isna()]
    assert len(dark) > 0
    assert (dark.liquidity_tier == "T4_dark_gt90d_or_never").all()
    assert np.isfinite(dark[["price_lo_90", "price_hi_90", "fair_clean_price"]].to_numpy()).all()


def test_online_beats_static_in_worst_window_under_regime_shift():
    market, _ = make_market(seed=21, n_issuers=80, n_days=200, stress_events=((0.85, 0.8),))
    r = run_pipeline(market, FAST)
    w = r.metrics["worst_10d_rolling_coverage_90"]
    assert w["online"] >= w["static"]
    assert r.metrics["intervals"]["90"]["adaptive_online"]["coverage"] >= r.metrics["intervals"]["90"]["static_mondrian_cqr"]["coverage"]
