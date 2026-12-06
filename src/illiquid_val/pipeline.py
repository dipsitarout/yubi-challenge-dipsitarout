"""End-to-end valuation pipeline with a strictly time-ordered evaluation protocol.

    [warm-up] -> [train days] -> [calibration days] -> [test days, streamed] -> as-of valuation

* The model is fit on train days only (prints flagged as fat-fingers are
  excluded from fitting; they are *kept* for calibration and testing so the
  reported coverage is honest about real-world dirty data).
* Conformal scores come from the calibration days only.
* Test days are processed in order; the online layer (quantile tracking by
  default, ACI as an ablation) sees a day's errors only after the day's
  intervals have been published.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data.market import MarketData
from .evaluation import diagnostics as dx
from .evaluation.metrics import coverage, mean_width, point_errors, wilson_interval, winkler
from .features.builder import TIER_NAMES, build_features
from .models.quantile_gbm import QuantileGBM
from .uncertainty.conformal import AdaptiveConformal, MondrianCQR, QuantileTracker, enforce_nesting

SPREAD_CLAMP_BPS = (-999.0, 19999.0)


@dataclass(frozen=True)
class PipelineConfig:
    levels: tuple[float, ...] = (0.80, 0.90, 0.95)
    warmup_days: int = 15
    train_frac: float = 0.55
    calib_frac: float = 0.20
    online: str = "quantile_tracking"  # or "aci"
    qt_lr: float = 2.0
    aci_gamma: float = 0.005
    min_group: int = 40
    mondrian: str = "tier_rating"  # or "tier": calibrate per liquidity tier x rating band (falls back to tier)
    random_state: int = 0
    gbm_iter: int = 250
    curve_levels: tuple[float, ...] = tuple(round(x, 2) for x in np.arange(0.50, 0.991, 0.01))


@dataclass
class PipelineResult:
    test: pd.DataFrame
    valuations: pd.DataFrame
    calibration_curve: pd.DataFrame
    daily: pd.DataFrame
    metrics: dict
    timings: dict = field(default_factory=dict)
    snap_features: pd.DataFrame | None = None
    valuer: "Valuer | None" = None


def _lvl(level: float) -> str:
    return f"{int(round(level * 100))}"


def _price_bounds(ctx, lo_bps, hi_bps):
    lo = np.clip(lo_bps, *SPREAD_CLAMP_BPS) / 1e4
    hi = np.clip(hi_bps, *SPREAD_CLAMP_BPS) / 1e4
    # price is decreasing in spread; clean price is floored at 0 (recovery cannot be negative)
    return np.maximum(ctx.clean_from_spread(hi), 0.0), ctx.clean_from_spread(lo)


class Valuer:
    """Fitted model + calibrated conformal layer; values any feature frame."""

    def __init__(self, model: QuantileGBM, cqr: MondrianCQR, levels, online=None):
        self.model, self.cqr, self.levels, self.online = model, cqr, tuple(sorted(levels)), online

    def spread_intervals(self, feats: pd.DataFrame, adaptive: bool = True):
        q = self.model.predict(feats)
        anchor = feats["anchor"].to_numpy()
        lo, mid, hi = anchor + q[:, 0], anchor + q[:, 1], anchor + q[:, 2]
        tiers = (feats["cgroup"] if "cgroup" in feats else feats["tier"]).to_numpy()
        raw = []
        for lv in self.levels:
            if adaptive and self.online is not None:
                raw.append(self.online.interval(lo, hi, tiers, lv))
            else:
                raw.append(self.cqr.interval(lo, hi, tiers, lv))
        return mid, enforce_nesting(mid, raw), (lo, hi)


_BAND_NAMES = ("AAA-AA", "A", "BBB", "BB-B")


def _group_name(k: int) -> str:
    k = int(k)
    return TIER_NAMES[k] if k < 100 else f"{TIER_NAMES[(k - 100) // 10]} x {_BAND_NAMES[(k - 100) % 10]}"


def calib_groups(frame: pd.DataFrame, cfg: "PipelineConfig") -> np.ndarray:
    tier = frame["tier"].to_numpy().astype(int)
    if cfg.mondrian != "tier_rating":
        return tier
    band = np.searchsorted([4, 7, 10], frame["rating_ord"].to_numpy().astype(int), side="right")
    return 100 + 10 * tier + band


def run_pipeline(market: MarketData, cfg: PipelineConfig = PipelineConfig()) -> PipelineResult:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    feats, snap, fb = build_features(market, warmup_days=cfg.warmup_days)
    feats["cgroup"], snap["cgroup"] = calib_groups(feats, cfg), calib_groups(snap, cfg)
    timings["features_s"] = time.perf_counter() - t0
    if feats.empty:
        raise ValueError("not enough trades after warm-up to build a training set")

    D = len(market.dates)
    n_eff = D - cfg.warmup_days
    d1 = cfg.warmup_days + int(n_eff * cfg.train_frac)
    d2 = d1 + int(n_eff * cfg.calib_frac)
    tr = feats[(feats.day_idx < d1) & ~feats.flagged_outlier]
    ca = feats[(feats.day_idx >= d1) & (feats.day_idx < d2)]
    te = feats[feats.day_idx >= d2].copy()
    if min(len(tr), len(ca), len(te)) < 50:
        raise ValueError(f"split too small: train={len(tr)} calib={len(ca)} test={len(te)}")

    t0 = time.perf_counter()
    model = QuantileGBM(max_iter=cfg.gbm_iter, random_state=cfg.random_state)
    model.fit(tr, (tr.spread_bps - tr.anchor).to_numpy())
    timings["fit_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    qc = model.predict(ca)
    a_c = ca.anchor.to_numpy()
    cqr = MondrianCQR(cfg.min_group).fit(a_c + qc[:, 0], a_c + qc[:, 2], ca.spread_bps.to_numpy(), ca.cgroup.to_numpy())
    if cfg.online == "aci":
        online = AdaptiveConformal(cqr, cfg.levels, gamma=cfg.aci_gamma)
    else:
        online = QuantileTracker(cqr, cfg.levels, lr=cfg.qt_lr)
    sigma_gauss = float(np.std(ca.spread_bps - ca.anchor))  # homoskedastic baseline
    timings["calibrate_s"] = time.perf_counter() - t0

    # ---- streamed test ---------------------------------------------------------------
    t0 = time.perf_counter()
    static = Valuer(model, cqr, cfg.levels)
    mid, s_bounds, (qlo, qhi) = static.spread_intervals(te, adaptive=False)
    te["pred_spread_bps"] = mid
    for lv, (lo, hi) in zip(static.levels, s_bounds):
        te[f"s_lo_{_lvl(lv)}"], te[f"s_hi_{_lvl(lv)}"] = lo, hi
    online_lo, online_hi = dx.stream_online(online, te, mid, qlo, qhi, static.levels, enforce_nesting)
    for lv in static.levels:
        te[f"online_lo_{_lvl(lv)}"], te[f"online_hi_{_lvl(lv)}"] = online_lo[lv], online_hi[lv]

    ctx = market.context(te.bond_idx.to_numpy(), te.day_idx.to_numpy())
    te["pred_clean_price"] = ctx.clean_from_spread(mid / 1e4)
    stale_bps = np.where(np.isfinite(te.bond_last_spread), te.bond_last_spread, te.matrix_spread).astype(float)
    te["stale_clean_price"] = ctx.clean_from_spread(stale_bps / 1e4)
    te["matrix_clean_price"] = ctx.clean_from_spread(te.matrix_spread.to_numpy(dtype=float) / 1e4)
    for lv in static.levels:
        k = _lvl(lv)
        te[f"p_lo_{k}"], te[f"p_hi_{k}"] = _price_bounds(ctx, te[f"online_lo_{k}"].to_numpy(), te[f"online_hi_{k}"].to_numpy())
    timings["test_stream_s"] = time.perf_counter() - t0

    if market.truth_trades is not None:
        te = te.merge(market.truth_trades[["trade_id", "true_clean_price"]], on="trade_id", how="left")

    # ---- out-of-sample diagnostics (computed after every model decision is frozen) ----
    t0 = time.perf_counter()
    stressed, regime_thr = dx.regime_labels(tr, te)
    te["regime"] = np.where(stressed, "stressed", "calm")
    diag = {
        "regime_rule": {"definition": "stressed if |5-day market-wide spread move| exceeds the training-window "
                                      f"{dx.REGIME_QUANTILE:.0%} quantile", "threshold_bps": regime_thr,
                        "stressed_test_rows": int(stressed.sum())},
        "online_method_benchmark": dx.online_method_benchmark(cqr, te, mid, qlo, qhi, static.levels, stressed,
                                                              enforce_nesting, QuantileTracker, AdaptiveConformal),
        "by_group": dx.group_diagnostics(te, stressed, fb.sectors, static.levels),
        "bias": dx.bias_decomposition(te, stressed),
        "bias_correction_experiment": dx.bias_correction_experiment(ca, a_c + qc[:, 1], te),
    }
    iss_codes = {iid: i for i, iid in enumerate(sorted({b.issuer_id for b in market.bonds}))}
    bond_issuer = np.array([iss_codes[b.issuer_id] for b in market.bonds])
    diag["liquidity_premium"] = dx.liquidity_premium(te, bond_issuer, seed=cfg.random_state)
    c_lo, c_hi = cqr.interval(a_c + qc[:, 0], a_c + qc[:, 2], ca.cgroup.to_numpy(), 0.90)
    scorer = dx.ReliabilityScorer(tr, (c_hi - c_lo) / 2, feats, len(fb.sectors))
    rel_te = scorer.score(te, (te.online_hi_90 - te.online_lo_90).to_numpy() / 2)
    te["reliability_score"], te["reliability_grade"] = rel_te.reliability_score.to_numpy(), rel_te.reliability_grade.to_numpy()
    diag["reliability_validation"] = dx.reliability_validation(te, rel_te)
    timings["diagnostics_s"] = time.perf_counter() - t0

    # ---- as-of valuation of the full live universe -------------------------------
    t0 = time.perf_counter()
    valuer = Valuer(model, cqr, cfg.levels, online)
    smid, sb, _ = valuer.spread_intervals(snap, adaptive=True)
    sctx = market.context(snap.bond_idx.to_numpy(), snap.day_idx.to_numpy())
    bonds = market.bonds
    val = pd.DataFrame({
        "asof": market.dates[-1].isoformat(),
        "bond_id": [bonds[i].bond_id for i in snap.bond_idx],
        "issuer_id": [bonds[i].issuer_id for i in snap.bond_idx],
        "rating": [bonds[i].rating for i in snap.bond_idx],
        "sector": [bonds[i].sector for i in snap.bond_idx],
        "liquidity_tier": [TIER_NAMES[t] for t in snap.tier],
        "days_since_last_trade": snap.days_since_bond.to_numpy(),
        "tenor_years": snap.tenor.round(4).to_numpy(),
        "matrix_spread_bps": snap.matrix_spread.round(2).to_numpy(),
        "fair_spread_bps": smid.round(2),
    })
    val["fair_clean_price"] = sctx.clean_from_spread(smid / 1e4).round(4)
    val["accrued"] = np.round(sctx.batch.accrued, 6)
    val["ytm"] = sctx.ytm_from_clean(val["fair_clean_price"].to_numpy()).round(6)
    val["spread_dv01"] = sctx.dv01(smid / 1e4).round(6)
    for lv, (lo, hi) in zip(valuer.levels, sb):
        k = _lvl(lv)
        plo, phi = _price_bounds(sctx, lo, hi)
        val[f"spread_lo_{k}"], val[f"spread_hi_{k}"] = lo.round(2), hi.round(2)
        val[f"price_lo_{k}"], val[f"price_hi_{k}"] = np.round(plo, 4), np.round(phi, 4)
    # An infinite conformal threshold is published explicitly instead of being silently capped.
    val["interval_unbounded"] = np.zeros(len(val), dtype=bool)
    for lv, (lo, hi) in zip(valuer.levels, sb):
        val["interval_unbounded"] |= ~np.isfinite(lo) | ~np.isfinite(hi)
    rel = scorer.score(snap, (sb[list(valuer.levels).index(0.90)][1] - sb[list(valuer.levels).index(0.90)][0]) / 2
                       if 0.90 in valuer.levels else np.full(len(snap), np.nan))
    for c in rel.columns:
        val[c] = rel[c].to_numpy()
    # ---- explainability: where does each fair spread come from? (all in bp, sums exactly) ----
    anchor = snap.anchor.to_numpy(dtype=float)
    matrix = snap.matrix_spread.to_numpy(dtype=float)
    val["peer_credit_spread_bps"] = matrix.round(2)  # rating x sector x maturity peer level today
    val["bond_specific_premium_bps"] = (anchor - matrix).round(2)  # bond/issuer's persistent deviation from peers
    val["model_adjustment_bps"] = (smid - anchor).round(2)  # learned correction (liquidity, staleness, momentum)
    last = snap.bond_last_spread.to_numpy(dtype=float)
    val["last_trade_spread_bps"] = np.round(last, 2)
    val["change_vs_last_trade_bps"] = np.round(smid - last, 2)
    val["market_move_since_last_trade_bps"] = snap.mkt_move_since_last.to_numpy(dtype=float).round(2)
    val["stale_last_trade_price"] = np.round(sctx.clean_from_spread(np.where(np.isfinite(last), last, matrix) / 1e4), 4)

    # ---- stress scenarios: full revaluation (not a duration approximation) ----
    base_px = sctx.clean_from_spread(smid / 1e4)
    # Parallel shifts. Under continuous compounding a parallel shift of the risk-free curve and the same shift
    # of the credit spread move the discount factor identically, so one repricing covers both families.
    for k in (25, 50, 100, 200):
        for sign, nm in ((1, "up"), (-1, "down")):
            val[f"stress_{nm}{k}bp_pct"] = np.round((sctx.clean_from_spread((smid + sign * k) / 1e4) / base_px - 1) * 100, 4)
    p_up, p_dn, h = sctx.clean_from_spread((smid + 25) / 1e4), sctx.clean_from_spread((smid - 25) / 1e4), 25e-4
    val["eff_duration"] = np.round((p_dn - p_up) / (2 * base_px * h), 4)  # diagnostic only; stress uses full repricing
    val["eff_convexity"] = np.round((p_up + p_dn - 2 * base_px) / (base_px * h * h), 3)
    # Downgrades re-price through the peer model at a worse rating; floored at 0 because sparse ratings can
    # make peer coefficients locally non-monotone and a downgrade must never tighten a spread.
    day_last = int(snap.day_idx.iloc[0])
    for notches in (1, 2):
        dg = np.maximum(fb.matrix_spread_with_rating_shift(snap.bond_idx.to_numpy(), day_last, notches) - matrix, 0.0)
        val[f"downgrade{notches}_spread_impact_bps"] = np.round(dg, 2)
        val[f"stress_downgrade{notches}_pct"] = np.round((sctx.clean_from_spread((smid + dg) / 1e4) / base_px - 1) * 100, 4)
    # Liquidity deterioration: the bond stops trading for 90 more business days; the model re-predicts
    # the spread and the calibrated interval from the degraded features (anchor unchanged).
    dark = snap.copy()
    dark["days_since_bond"] = np.where(np.isfinite(dark.days_since_bond), dark.days_since_bond + 90, np.nan)
    dark["n_trades_60d"] = 0.0
    dark["tier"] = len(TIER_NAMES) - 1
    dark["cgroup"] = calib_groups(dark, cfg)
    dmid, dsb, _ = valuer.spread_intervals(dark, adaptive=True)
    i90 = list(valuer.levels).index(0.90) if 0.90 in valuer.levels else len(valuer.levels) // 2
    val["liquidity_stress_spread_change_bps"] = np.round(dmid - smid, 2)
    val["stress_liquidity_pct"] = np.round((sctx.clean_from_spread(dmid / 1e4) / base_px - 1) * 100, 4)
    val["liquidity_stress_width90_change_bps"] = np.round((dsb[i90][1] - dsb[i90][0]) - (sb[i90][1] - sb[i90][0]), 2)
    if market.truth_snapshot is not None:
        val = val.merge(market.truth_snapshot[["bond_id", "true_clean_price"]], on="bond_id", how="left")
    timings["asof_valuation_s"] = time.perf_counter() - t0
    timings["asof_bonds_per_s"] = len(val) / max(timings["asof_valuation_s"], 1e-9)

    # ---- metrics -----------------------------------------------------------------------
    metrics = _metrics(market, cfg, feats, tr, ca, te, val, sigma_gauss, cqr, online, (d1, d2))
    metrics["diagnostics"] = diag
    # Per-bond confidence metrics: band half-width plus the out-of-sample evidence for that tier.
    if "spread_lo_90" in val:
        val["half_width_90_bps"] = ((val["spread_hi_90"] - val["spread_lo_90"]) / 2).round(2)
        val["half_width_90_price_pct"] = ((val["price_hi_90"] - val["price_lo_90"]) / 2 / val["fair_clean_price"] * 100).round(4)
        tier_cov = {t: v["coverage"] for t, v in metrics["intervals"]["90"]["adaptive_online"]["by_tier"].items()}
        val["tier_oos_coverage_90"] = val["liquidity_tier"].map(tier_cov).round(4)
    curve = _calibration_curve(te, model, cqr, cfg)
    daily = _daily(te, cfg)
    daily["date"] = [market.dates[int(i)].isoformat() for i in daily.day_idx]
    daily["stressed_share"] = te.groupby("day_idx").regime.apply(lambda r: float((r == "stressed").mean())).reindex(daily.day_idx).to_numpy()
    return PipelineResult(te, val, curve, daily, metrics, timings, snap, valuer)


def _calibration_curve(te, model, cqr, cfg) -> pd.DataFrame:
    q = model.predict(te)
    a = te.anchor.to_numpy()
    y = te.spread_bps.to_numpy()
    rows = []
    for lv in cfg.curve_levels:
        lo, hi = cqr.interval(a + q[:, 0], a + q[:, 2], te.cgroup.to_numpy(), lv)
        row = {"nominal": lv, "empirical": coverage(y, lo, hi)}
        for t in range(len(TIER_NAMES)):
            m = te.tier.to_numpy() == t
            row[f"empirical_{TIER_NAMES[t]}"] = coverage(y[m], lo[m], hi[m]) if m.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _daily(te, cfg) -> pd.DataFrame:
    lv = _lvl(0.90 if 0.90 in cfg.levels else cfg.levels[len(cfg.levels) // 2])
    y = te.spread_bps
    d = pd.DataFrame({
        "day_idx": te.day_idx,
        "static_hit": (y >= te[f"s_lo_{lv}"]) & (y <= te[f"s_hi_{lv}"]),
        "online_hit": (y >= te[f"online_lo_{lv}"]) & (y <= te[f"online_hi_{lv}"]),
        "abs_err": (y - te.pred_spread_bps).abs(),
    })
    g = d.groupby("day_idx").agg(n=("static_hit", "size"), static_cov=("static_hit", "mean"),
                                 online_cov=("online_hit", "mean"), mae_bps=("abs_err", "mean")).reset_index()
    w = 10
    num_s = (g.static_cov * g.n).rolling(w, min_periods=1).sum()
    num_a = (g.online_cov * g.n).rolling(w, min_periods=1).sum()
    den = g.n.rolling(w, min_periods=1).sum()
    g["static_cov_10d"], g["online_cov_10d"] = num_s / den, num_a / den
    g["level"] = int(lv) / 100
    return g


def _metrics(market, cfg, feats, tr, ca, te, val, sigma, cqr, online, splits) -> dict:
    y = te.spread_bps.to_numpy()
    tiers = te.tier.to_numpy()
    stale = np.where(np.isfinite(te.bond_last_spread), te.bond_last_spread, te.matrix_spread)
    point = {
        "model_cqr_median": point_errors(y, te.pred_spread_bps),
        "baseline_rolled_anchor": point_errors(y, te.anchor),
        "baseline_matrix_only": point_errors(y, te.matrix_spread),
        "baseline_stale_last_trade": point_errors(y, stale),
    }
    point_by_tier = {
        TIER_NAMES[t]: {"model": point_errors(y[tiers == t], te.pred_spread_bps[tiers == t]),
                        "stale_last_trade": point_errors(y[tiers == t], stale[tiers == t])}
        for t in range(len(TIER_NAMES)) if (tiers == t).any()
    }

    from scipy.stats import norm

    intervals = {}
    for lv in cfg.levels:
        k = _lvl(lv)
        out = {}
        for mode, lo_c, hi_c in (("static_mondrian_cqr", "s_lo_", "s_hi_"), ("adaptive_online", "online_lo_", "online_hi_")):
            lo, hi = te[lo_c + k].to_numpy(), te[hi_c + k].to_numpy()
            hit = (y >= lo) & (y <= hi)
            by = {}
            for t in range(len(TIER_NAMES)):
                m = tiers == t
                if m.any():
                    by[TIER_NAMES[t]] = {"n": int(m.sum()), "coverage": float(hit[m].mean()),
                                         "wilson95": wilson_interval(int(hit[m].sum()), int(m.sum())),
                                         "mean_width_bps": mean_width(lo[m], hi[m])}
            fin = np.isfinite(lo) & np.isfinite(hi)  # unbounded intervals are reported, not hidden
            out[mode] = {"coverage": float(hit.mean()), "wilson95": wilson_interval(int(hit.sum()), len(hit)),
                         "mean_width_bps": mean_width(lo, hi), "median_width_bps": float(np.median((hi - lo)[fin])),
                         "unbounded_frac": float(1 - fin.mean()),
                         "winkler_bps_bounded_rows": winkler(y[fin], lo[fin], hi[fin], 1 - lv), "by_tier": by}
        z = norm.ppf(0.5 + lv / 2)
        glo, ghi = te.anchor - z * sigma, te.anchor + z * sigma
        ghit = (y >= glo) & (y <= ghi)
        out["baseline_gaussian_homoskedastic"] = {
            "coverage": float(ghit.mean()), "mean_width_bps": float(2 * z * sigma),
            "winkler_bps": winkler(y, glo, ghi, 1 - lv),
            "by_tier": {TIER_NAMES[t]: float(ghit[tiers == t].mean()) for t in range(len(TIER_NAMES)) if (tiers == t).any()},
        }
        p_lo, p_hi, px = te[f"p_lo_{k}"].to_numpy(), te[f"p_hi_{k}"].to_numpy(), te.clean_price.to_numpy()
        price_hit = (px >= p_lo - 1e-9) & (px <= p_hi + 1e-9)
        online_hit = (y >= te[f"online_lo_{k}"]) & (y <= te[f"online_hi_{k}"])
        out["price_space_coverage"] = float(price_hit.mean())
        out["price_vs_spread_disagreements"] = int((price_hit != online_hit.to_numpy()).sum())
        out["mean_width_price_pts"] = mean_width(p_lo, p_hi)
        out["median_width_price_pts"] = float(np.nanmedian(p_hi - p_lo))
        if "true_clean_price" in te:
            tp = te.true_clean_price.to_numpy()
            ok = np.isfinite(tp)
            out["latent_fair_value_coverage"] = coverage(tp[ok], p_lo[ok], p_hi[ok])
        intervals[k] = out

    T = len(te)
    snap_cov = {}
    if "true_clean_price" in val:
        for lv in cfg.levels:
            k = _lvl(lv)
            ok = val.true_clean_price.notna()
            snap_cov[k] = coverage(val.true_clean_price[ok], val[f"price_lo_{k}"][ok], val[f"price_hi_{k}"][ok])

    daily = _daily(te, cfg)
    fo = feats.flagged_outlier
    detection = {"flagged_prints": int(fo.sum())}
    if market.truth_trades is not None and "fat_finger" in market.truth_trades:
        ff = feats[["trade_id"]].merge(market.truth_trades[["trade_id", "fat_finger"]], on="trade_id", how="left")
        ff = ff.fat_finger.fillna(False).astype(bool).to_numpy()
        tp = int((fo.to_numpy() & ff).sum())
        detection.update({"true_fat_fingers": int(ff.sum()), "detected": tp,
                          "recall": tp / max(int(ff.sum()), 1), "precision": tp / max(int(fo.sum()), 1)})
    if "print_status" in feats:
        st_ = feats.print_status.to_numpy()
        rej_m = st_ == "suspicious_rejected"
        detection["suspicious_released_as_genuine"] = int((st_ == "suspicious_released").sum())
        detection["suspicious_never_confirmed"] = int(rej_m.sum())
        if market.truth_trades is not None and "fat_finger" in market.truth_trades:
            detection["precision_never_confirmed"] = int((rej_m & ff).sum()) / max(int(rej_m.sum()), 1)
            detection["genuine_prints_held_frac_of_all"] = int((rej_m & ~ff).sum()) / max(len(feats), 1)
            detection["note"] = ("flagged prints are held, never deleted: excluded from model learning until a second "
                                 "print confirms them, but always kept in the coverage/accuracy evaluation")

    # ---- objective 2: accuracy against the latent *fair value* (synthetic truth only) ----
    fair_value = {}
    if "true_clean_price" in te:
        tp_ = te.true_clean_price.to_numpy(dtype=float)
        okf = np.isfinite(tp_)
        for name, col in (("model", "pred_clean_price"), ("baseline_stale_last_trade", "stale_clean_price"),
                          ("baseline_matrix_only", "matrix_clean_price")):
            est = te[col].to_numpy(dtype=float)
            fair_value[name] = point_errors(tp_[okf], est[okf])  # price points per 100 face
        if "true_clean_price" in val:
            okv = val.true_clean_price.notna()
            fair_value["asof_model"] = point_errors(val.true_clean_price[okv], val.fair_clean_price[okv])
            fair_value["asof_baseline_stale_last_trade"] = point_errors(val.true_clean_price[okv], val.stale_last_trade_price[okv])


    stress = {}
    for c in [c for c in val.columns if c.startswith("stress_")]:
        stress[c] = {"mean_pct": float(val[c].mean()),
                     "by_tier": {t: float(g[c].mean()) for t, g in val.groupby("liquidity_tier")}}
    d = market.dates
    split_dates = {"history": [d[0].isoformat(), d[-1].isoformat()],
                   "warmup": [d[0].isoformat(), d[cfg.warmup_days - 1].isoformat()],
                   "train": [d[cfg.warmup_days].isoformat(), d[splits[0] - 1].isoformat()],
                   "calibration": [d[splits[0]].isoformat(), d[splits[1] - 1].isoformat()],
                   "test": [d[splits[1]].isoformat(), d[-1].isoformat()],
                   "valuation_asof": d[-1].isoformat()}
    return {
        "data_quality": market.quality,
        "universe": {"bonds": len(market.bonds), "days": len(market.dates), "asof": market.dates[-1].isoformat(),
                     "asof_bonds_valued": int(len(val))},
        "splits": {"train_days": [cfg.warmup_days, splits[0] - 1], "calib_days": [splits[0], splits[1] - 1],
                   "test_days": [splits[1], len(market.dates) - 1],
                   "n_train": int(len(tr)), "n_calib": int(len(ca)), "n_test": int(T)},
        "point_bps_vs_trade_spread": point,
        "point_by_tier": point_by_tier,
        "intervals": intervals,
        "worst_10d_rolling_coverage_90": {"static": float(daily.static_cov_10d.min()), "online": float(daily.online_cov_10d.min())},
        "online_method": {"name": cfg.online, "qt_lr": cfg.qt_lr, "aci_gamma": cfg.aci_gamma},
        "asof_latent_fair_value_coverage": snap_cov,
        "outlier_detection": detection,
        "point_price_pts_vs_latent_fair_value": fair_value,
        "stress_scenarios": stress,
        "split_dates": split_dates,
        "calibration_scores_per_group": {_group_name(k): int(len(v)) for k, v in sorted(cqr.group_scores.items())},
    }
