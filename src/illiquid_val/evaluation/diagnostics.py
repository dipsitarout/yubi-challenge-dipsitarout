"""Out-of-sample diagnostics: where the engine is right, where it is not, and why.

Everything here is computed from the chronological test window only, after all model and
calibration decisions were frozen. Nothing in this module feeds back into the valuations.

Conventions
-----------
* error = actual spread - predicted spread (bp). Positive bias => the model predicted too
  *tight* a spread, i.e. too *high* a price.
* "Coverage" is marginal coverage of a *prediction interval* over the evaluated rows; it is
  not a statement that any single bond has that probability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.builder import TIER_NAMES
from ..instruments.bond import RATING_SCALE
from .metrics import wilson_interval, winkler

RATING_BANDS = (("AAA to AA-", 0, 3), ("A+ to A-", 4, 6), ("BBB+ to BBB-", 7, 9), ("BB+ to B", 10, 13))
MATURITY_BUCKETS = ((0, 2, "< 2y"), (2, 5, "2-5y"), (5, 10, "5-10y"), (10, 99, "10y +"))
REGIME_QUANTILE = 0.95  # |5-day market move| above the training-window 95th percentile = stressed


# ----------------------------------------------------------------------------------------
# streaming evaluation of an online conformal method (publish first, then learn)
# ----------------------------------------------------------------------------------------
def stream_online(online, te: pd.DataFrame, mid, qlo, qhi, levels, enforce_nesting):
    y = te.spread_bps.to_numpy()
    tiers = te.cgroup.to_numpy()
    days = te.day_idx.to_numpy()
    lo_out = {lv: np.empty(len(te)) for lv in levels}
    hi_out = {lv: np.empty(len(te)) for lv in levels}
    for day in np.unique(days):
        rows = np.nonzero(days == day)[0]
        raw = [online.interval(qlo[rows], qhi[rows], tiers[rows], lv) for lv in levels]
        nested = enforce_nesting(mid[rows], raw)
        for lv, (lo, hi) in zip(levels, nested):
            lo_out[lv][rows], hi_out[lv][rows] = lo, hi
            online.update(tiers[rows], lv, (y[rows] < lo) | (y[rows] > hi))  # revealed after publishing
    return lo_out, hi_out


def regime_labels(train: pd.DataFrame, te: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Data-driven regime flag usable on real data: large recent market-wide spread moves."""
    thr = float(np.nanquantile(np.abs(train.mkt_move_5d.to_numpy(dtype=float)), REGIME_QUANTILE))
    return np.abs(te.mkt_move_5d.to_numpy(dtype=float)) > thr, thr


def _interval_stats(y, lo, hi, level):
    hit = (y >= lo) & (y <= hi)
    n = len(y)
    fin = np.isfinite(lo) & np.isfinite(hi)
    k = int(hit.sum())
    return {"n": n, "coverage": k / n if n else float("nan"), "wilson95": wilson_interval(k, n),
            "mean_width_bps": float(np.mean((hi - lo)[fin])) if fin.any() else float("nan"),
            "interval_score_bps": winkler(y[fin], lo[fin], hi[fin], 1 - level) if fin.any() else float("nan"),
            "unbounded_frac": float(1 - fin.mean()) if n else float("nan")}


def _worst_rolling(days, hit, window=10):
    g = pd.DataFrame({"d": days, "h": hit}).groupby("d").h.agg(["sum", "size"])
    s = g["sum"].rolling(window, min_periods=window).sum() / g["size"].rolling(window, min_periods=window).sum()
    return float(s.min()) if s.notna().any() else float("nan")


def online_method_benchmark(cqr, te, mid, qlo, qhi, levels, stressed, enforce_nesting, QuantileTracker, AdaptiveConformal):
    """Same frozen model and calibration set; only the online uncertainty layer differs."""
    y = te.spread_bps.to_numpy()
    days = te.day_idx.to_numpy()
    tiers = te.cgroup.to_numpy()
    methods = {"Static split CQR (no online update)": None}
    for g in (0.005, 0.02):
        methods[f"ACI, gamma={g}"] = ("aci", g)
    for lr in (0.5, 1.0, 2.0, 4.0):
        methods[f"Quantile tracking, lr={lr}" + (" (default)" if lr == 2.0 else "")] = ("qt", lr)
    out = {}
    for name, spec in methods.items():
        if spec is None:
            raw = [cqr.interval(qlo, qhi, tiers, lv) for lv in levels]
            nested = enforce_nesting(mid, raw)
            lo_d = {lv: lo for lv, (lo, hi) in zip(levels, nested)}
            hi_d = {lv: hi for lv, (lo, hi) in zip(levels, nested)}
        else:
            kind, p = spec
            on = AdaptiveConformal(cqr, levels, gamma=p) if kind == "aci" else QuantileTracker(cqr, levels, lr=p)
            lo_d, hi_d = stream_online(on, te, mid, qlo, qhi, levels, enforce_nesting)
        res = {}
        for lv in levels:
            lo, hi = lo_d[lv], hi_d[lv]
            st = _interval_stats(y, lo, hi, lv)
            hit = (y >= lo) & (y <= hi)
            st["coverage_stressed_days"] = float(hit[stressed].mean()) if stressed.any() else float("nan")
            st["coverage_calm_days"] = float(hit[~stressed].mean()) if (~stressed).any() else float("nan")
            st["worst_10d_coverage"] = _worst_rolling(days, hit)
            res[f"{int(round(lv * 100))}"] = st
        out[name] = res
    return out


# ----------------------------------------------------------------------------------------
# conditional diagnostics by group
# ----------------------------------------------------------------------------------------
def _groupings(te: pd.DataFrame, stressed: np.ndarray, sectors) -> dict[str, np.ndarray]:
    r = te.rating_ord.to_numpy(dtype=int)
    band = np.empty(len(te), dtype=object)
    for name, a, b in RATING_BANDS:
        band[(r >= a) & (r <= b)] = name
    ten = te.tenor.to_numpy(dtype=float)
    mat = np.empty(len(te), dtype=object)
    for a, b, name in MATURITY_BUCKETS:
        mat[(ten >= a) & (ten < b)] = name
    sec = np.array([sectors[int(i)] if 0 <= int(i) < len(sectors) else "?" for i in te.sector_code], dtype=object)
    return {"Liquidity tier": np.array([TIER_NAMES[t] for t in te.tier], dtype=object),
            "Rating band": band, "Sector": sec, "Maturity": mat,
            "Market regime": np.where(stressed, "Stressed", "Calm").astype(object)}


def group_diagnostics(te, stressed, sectors, levels) -> dict:
    y = te.spread_bps.to_numpy()
    err = y - te.pred_spread_bps.to_numpy()
    out = {}
    for gname, lab in _groupings(te, stressed, sectors).items():
        rows = {}
        order = [n for n, *_ in RATING_BANDS] if gname == "Rating band" else \
            [n for *_, n in MATURITY_BUCKETS] if gname == "Maturity" else sorted(set(lab))
        for g in order:
            m = lab == g
            if not m.any():
                continue
            r = {"n": int(m.sum()), "bias_mean_bps": float(err[m].mean()), "bias_median_bps": float(np.median(err[m])),
                 "mae_bps": float(np.abs(err[m]).mean())}
            for lv in levels:
                k = f"{int(round(lv * 100))}"
                lo, hi = te[f"online_lo_{k}"].to_numpy()[m], te[f"online_hi_{k}"].to_numpy()[m]
                st = _interval_stats(y[m], lo, hi, lv)
                r[f"coverage_{k}"] = st["coverage"]
                if k == "90":
                    r["wilson95_90"] = st["wilson95"]
                    r["mean_width_90_bps"] = st["mean_width_bps"]
                    r["interval_score_90_bps"] = st["interval_score_bps"]
            rows[str(g)] = r
        out[gname] = rows
    return out


def bias_decomposition(te, stressed) -> dict:
    """Is the mean bias a tail effect? Compare mean vs median and calm vs stressed days."""
    err = te.spread_bps.to_numpy() - te.pred_spread_bps.to_numpy()
    q = np.quantile(np.abs(err), 0.95)
    trimmed = err[np.abs(err) <= q]
    return {"mean_bps": float(err.mean()), "median_bps": float(np.median(err)),
            "mean_excluding_largest_5pct_bps": float(trimmed.mean()),
            "mean_calm_days_bps": float(err[~stressed].mean()) if (~stressed).any() else float("nan"),
            "mean_stressed_days_bps": float(err[stressed].mean()) if stressed.any() else float("nan"),
            "share_of_total_error_sum_from_stressed_days": float(err[stressed].sum() / err.sum()) if err.sum() else float("nan"),
            "stressed_rows": int(stressed.sum()), "calm_rows": int((~stressed).sum())}


def bias_correction_experiment(ca, mid_c, te) -> dict:
    """Would a constant bias correction learned on the *calibration* window help on test?"""
    shift = float(np.median(ca.spread_bps.to_numpy() - mid_c))
    y = te.spread_bps.to_numpy()
    p = te.pred_spread_bps.to_numpy()
    mae0, mae1 = float(np.abs(y - p).mean()), float(np.abs(y - p - shift).mean())
    return {"calibration_median_bias_bps": shift, "test_mae_without_bps": mae0, "test_mae_with_bps": mae1,
            "applied": False,
            "decision": ("not applied: a calibration-window correction does not reduce test error"
                         if mae1 >= mae0 else "not applied by default; improvement is reported for transparency")}


# ----------------------------------------------------------------------------------------
# illiquidity premium with uncertainty and controls
# ----------------------------------------------------------------------------------------
def liquidity_premium(te: pd.DataFrame, bond_issuer: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Median (trade spread - peer level) by tier, relative to T1.

    The peer level already controls for rating, sector and maturity. Rows are clustered by bond
    (one bond trades many times), so confidence intervals use a bond-level cluster bootstrap.
    A second, issuer-matched estimate compares each bond only with T1 trades of the *same issuer*,
    which removes issuer credit quality from the comparison (selection-bias control).
    """
    rng = np.random.default_rng(seed)
    resid = (te.spread_bps - te.matrix_spread).to_numpy(dtype=float)
    tier = te.tier.to_numpy()
    bond = te.bond_idx.to_numpy()
    issuer = bond_issuer[bond]
    ok = np.isfinite(resid)
    resid, tier, bond, issuer = resid[ok], tier[ok], bond[ok], issuer[ok]
    r_ord = te.rating_ord.to_numpy()[ok]
    tenor = te.tenor.to_numpy(dtype=float)[ok]

    def boot_median(vals, ids):
        u = np.unique(ids)
        groups = [vals[ids == b] for b in u]
        meds = np.empty(n_boot)
        for i in range(n_boot):
            pick = rng.integers(0, len(u), len(u))
            meds[i] = np.median(np.concatenate([groups[j] for j in pick]))
        return meds

    base = tier == 0
    base_boot = boot_median(resid[base], bond[base]) if base.any() else None
    base_med = float(np.median(resid[base])) if base.any() else 0.0
    # issuer-matched: each issuer's T1 median residual in the test window
    iss_t1 = pd.Series(resid[base]).groupby(issuer[base]).median()
    out = {}
    for t in range(len(TIER_NAMES)):
        m = tier == t
        if not m.any():
            continue
        row = {"n_trades": int(m.sum()), "n_bonds": int(len(np.unique(bond[m]))),
               "premium_vs_T1_bps": float(np.median(resid[m]) - base_med),
               "mean_rating": RATING_SCALE[int(round(float(r_ord[m].mean())))],
               "high_yield_share": float((r_ord[m] >= 10).mean()), "mean_tenor_years": float(tenor[m].mean())}
        if t > 0 and base_boot is not None:
            diff = boot_median(resid[m], bond[m]) - base_boot
            lo, hi = np.quantile(diff, [0.025, 0.975])
            p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
            row.update({"ci95_bps": [float(lo), float(hi)], "p_value_bootstrap": float(min(p, 1.0)),
                        "significant_5pct": bool(lo > 0 or hi < 0)})
            has = np.isin(issuer[m], iss_t1.index)
            if has.any():
                matched = resid[m][has] - iss_t1.reindex(issuer[m][has]).to_numpy()
                row["issuer_matched_premium_bps"] = float(np.median(matched))
                row["issuer_matched_n"] = int(has.sum())
        out[TIER_NAMES[t]] = row
    return out


# ----------------------------------------------------------------------------------------
# valuation reliability score (model-risk flag per bond)
# ----------------------------------------------------------------------------------------
RELIABILITY_FEATURES = ("tenor", "coupon", "matrix_scale", "mkt_move_5d")


class ReliabilityScorer:
    """Rule-based 0-100 score; each component is in [0, 1] and they are averaged.

    * freshness   - liquidity tier (T1=1, T2=2/3, T3=1/3, T4=0)
    * precision   - 1 - percentile of the 90% half-width among calibration-window intervals
    * peer support- accepted trades in the same rating band and sector over the previous 15 days (cap 20)
    * in-domain   - 1 if every key feature lies inside the training 1-99% range, else 0
    Grades: A >= 75, B >= 55, C >= 35, D < 35. Validated on the test window (see report).
    """

    def __init__(self, train: pd.DataFrame, calib_half_widths: np.ndarray, all_trades: pd.DataFrame, n_sectors: int):
        self.ref = np.sort(np.asarray(calib_half_widths, float)[np.isfinite(calib_half_widths)])
        self.box = {f: np.nanquantile(train[f].to_numpy(dtype=float), [0.01, 0.99]) for f in RELIABILITY_FEATURES}
        acc = all_trades[~all_trades.flagged_outlier]
        key = (acc.rating_ord.to_numpy(dtype=int) // 4) * 64 + acc.sector_code.to_numpy(dtype=int)
        cnt = pd.crosstab(key, acc.day_idx.to_numpy())
        self.days = cnt.columns.to_numpy()
        self.cum = cnt.to_numpy().cumsum(axis=1)
        self.keys = {k: i for i, k in enumerate(cnt.index.to_numpy())}

    def _peers(self, rating_ord, sector_code, day):
        out = np.zeros(len(day))
        for i, (r, s, d) in enumerate(zip(rating_ord.astype(int), sector_code.astype(int), day.astype(int))):
            row = self.keys.get((r // 4) * 64 + s)
            if row is None:
                continue
            c = self.cum[row]
            hi = np.searchsorted(self.days, d, side="left") - 1  # strictly before day d
            lo = np.searchsorted(self.days, d - 15, side="left") - 1
            out[i] = (c[hi] if hi >= 0 else 0) - (c[lo] if lo >= 0 else 0)
        return out

    def score(self, feats: pd.DataFrame, half_width_90: np.ndarray) -> pd.DataFrame:
        fresh = 1 - feats.tier.to_numpy(dtype=float) / 3
        hw = np.asarray(half_width_90, float)
        prec = 1 - np.searchsorted(self.ref, np.where(np.isfinite(hw), hw, np.inf)) / max(len(self.ref), 1)
        peers = self._peers(feats.rating_ord.to_numpy(), feats.sector_code.to_numpy(), feats.day_idx.to_numpy())
        peer = np.minimum(peers / 20, 1.0)
        inside = np.ones(len(feats), bool)
        for f, (a, b) in self.box.items():
            v = feats[f].to_numpy(dtype=float)
            inside &= ~np.isfinite(v) | ((v >= a) & (v <= b))
        s = 100 * (fresh + prec + peer + inside.astype(float)) / 4
        grade = np.select([s >= 75, s >= 55, s >= 35], ["A", "B", "C"], "D")
        return pd.DataFrame({"reliability_score": np.round(s, 1), "reliability_grade": grade,
                             "peer_trades_15d": peers.astype(int), "in_training_domain": inside})


def reliability_validation(te, rel: pd.DataFrame) -> dict:
    y = te.spread_bps.to_numpy()
    err = np.abs(y - te.pred_spread_bps.to_numpy())
    lo, hi = te.online_lo_90.to_numpy(), te.online_hi_90.to_numpy()
    out = {}
    for g in "ABCD":
        m = rel.reliability_grade.to_numpy() == g
        if m.any():
            out[g] = {"n": int(m.sum()), "mae_bps": float(err[m].mean()), "median_ae_bps": float(np.median(err[m])),
                      "coverage_90": float(((y >= lo) & (y <= hi))[m].mean()),
                      "mean_width_90_bps": float(np.nanmean((hi - lo)[m]))}
    return out
