"""Point-in-time feature construction (strictly no look-ahead).

The builder replays the market day by day. For day t it first emits features
for every query on t using only state from days < t, then ingests t's trades.

Three ideas carry most of the signal for an illiquid bond:

1. **Matrix spread** - a robust (Huber-IRLS) ridge regression of recent
   accepted trade spreads on rating, sector and tenor, refit every day on an
   exponentially weighted trailing window. This prices bonds that never trade.
2. **Residual memory** - each bond (and issuer) remembers how far its last
   accepted print sat from the matrix. Model anchor = matrix + that residual.
3. **Robust print filter** - a print far from its expected level is held as
   *pending*, not ingested; a second print confirming the move within 10 days
   promotes it (genuine repricing) while an isolated fat-finger is discarded.

The anchor makes the learning target shift-invariant (``spread - anchor``),
so tree models do not need to extrapolate spread *levels* in a stress regime.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.market import MarketData
from ..instruments.bond import RATING_SCALE

TIER_NAMES = ("T1_active_le5d", "T2_recent_6_30d", "T3_stale_31_90d", "T4_dark_gt90d_or_never")
FEATURES = (
    "rating_ord", "sector_code", "tenor", "coupon", "freq",
    "matrix_spread", "matrix_scale", "anchor",
    "days_since_bond", "bond_last_resid", "bond_ewma_resid", "n_trades_60d",
    "days_since_issuer", "issuer_last_resid",
    "mkt_move_since_last", "mkt_move_5d", "pending_outlier",
)
CATEGORICAL = ("sector_code",)


def liquidity_tier(days_since: np.ndarray) -> np.ndarray:
    d = np.asarray(days_since, dtype=float)
    tier = np.full(d.shape, 3, dtype=np.int64)
    tier[d <= 90] = 2
    tier[d <= 30] = 1
    tier[d <= 5] = 0
    tier[~np.isfinite(d)] = 3
    return tier


def robust_ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float = 1.0, iters: int = 5):
    """Huber-IRLS ridge (intercept unpenalised). Returns (beta, robust residual scale)."""
    P = np.eye(X.shape[1]) * lam
    P[0, 0] = 0.0
    hw = np.ones_like(y)
    scale = 1.0
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        W = w * hw
        A = X.T @ (X * W[:, None]) + P
        beta = np.linalg.solve(A, X.T @ (W * y))
        r = y - X @ beta
        scale = 1.4826 * float(np.median(np.abs(r))) + 1e-6
        c = 1.345 * scale
        a = np.abs(r)
        hw = np.where(a <= c, 1.0, c / np.maximum(a, 1e-12))
    return beta, scale


@dataclass
class _BondState:
    last_resid: float = np.nan
    last_spread: float = np.nan
    ewma_resid: float = np.nan
    last_day: int = -1
    pending_spread: float = np.nan
    pending_day: int = -1
    pending_id: object = None


class FeatureBuilder:
    def __init__(self, market: MarketData, window: int = 15, halflife: float = 5.0,
                 outlier_floor_bps: float = 75.0, confirm_bps: float = 40.0, confirm_days: int = 10,
                 hist_mult: float = 4.0):
        self.m = market
        self.window, self.halflife = window, halflife
        self.outlier_floor, self.confirm_bps, self.confirm_days = outlier_floor_bps, confirm_bps, confirm_days
        self.hist_mult = hist_mult
        bonds = market.bonds
        self.n_r = len(RATING_SCALE)
        self.sectors = sorted({b.sector for b in bonds})
        sec_code = {s: i for i, s in enumerate(self.sectors)}
        self.rating = np.array([b.rating_ordinal for b in bonds], dtype=np.int64)
        self.sector = np.array([sec_code[b.sector] for b in bonds], dtype=np.int64)
        self.mat_ord = np.array([b.maturity.toordinal() for b in bonds], dtype=np.int64)
        self.iss_ord = np.array([b.issue_date.toordinal() for b in bonds], dtype=np.int64)
        self.coupon = np.array([b.coupon for b in bonds])
        self.freq = np.array([b.freq for b in bonds], dtype=np.int64)
        issuers = sorted({b.issuer_id for b in bonds})
        iss_code = {s: i for i, s in enumerate(issuers)}
        self.issuer = np.array([iss_code[b.issuer_id] for b in bonds], dtype=np.int64)
        self.state = [_BondState() for _ in bonds]
        self.iss_last_resid = np.full(len(issuers), np.nan)
        self.iss_last_day = np.full(len(issuers), -1, dtype=np.int64)
        self.trade_days: dict[int, list[int]] = defaultdict(list)
        self.accepted: list[tuple[int, int, float]] = []  # (day, bond, spread_bps)
        self.beta: np.ndarray | None = None
        self.scale = np.nan
        self.mkt_level: dict[int, float] = {}
        # Suspicious prints are *held*, not discarded: a later print confirming the move releases
        # them (genuine repricing); a later print at the old level rejects them (bad print).
        self.released_ids: set = set()

    # ---- matrix model --------------------------------------------------------------
    def _design(self, bond_idx: np.ndarray, day: int) -> np.ndarray:
        n = len(bond_idx)
        tenor = np.maximum(self.mat_ord[bond_idx] - self.m.date_ord[day], 0) / 365.0
        lt = np.log1p(tenor)
        X = np.zeros((n, 1 + self.n_r + len(self.sectors) + 2))
        X[:, 0] = 1.0
        X[np.arange(n), 1 + self.rating[bond_idx]] = 1.0
        X[np.arange(n), 1 + self.n_r + self.sector[bond_idx]] = 1.0
        X[:, -2] = lt
        X[:, -1] = lt * self.rating[bond_idx] / 10.0
        return X

    def matrix_spread(self, bond_idx: np.ndarray, day: int) -> np.ndarray:
        if self.beta is None:
            return np.full(len(bond_idx), np.nan)
        return self._design(np.asarray(bond_idx), day) @ self.beta

    def matrix_spread_with_rating_shift(self, bond_idx: np.ndarray, day: int, notches: int = 1) -> np.ndarray:
        """Peer-model spread if each bond's rating moved by ``notches`` (positive = downgrade)."""
        saved = self.rating
        try:
            self.rating = np.clip(saved + notches, 0, self.n_r - 1)
            return self.matrix_spread(bond_idx, day)
        finally:
            self.rating = saved

    def _refit(self, day: int) -> None:
        lo = day - self.window
        rows = self.accepted = [r for r in self.accepted if r[0] > lo]  # prune to window: O(window) memory
        if len(rows) < 30:
            return
        d = np.array([r[0] for r in rows])
        b = np.array([r[1] for r in rows])
        y = np.array([r[2] for r in rows])
        # Design uses each print's own date (tenor at trade time).
        X = np.vstack([self._design(b[d == k], int(k)) for k in np.unique(d)])
        y = np.concatenate([y[d == k] for k in np.unique(d)])
        dd = np.concatenate([d[d == k] for k in np.unique(d)])
        w = 0.5 ** ((day - dd) / self.halflife)
        self.beta, self.scale = robust_ridge(X, y, w)
        live = np.nonzero((self.iss_ord <= self.m.date_ord[day]) & (self.mat_ord > self.m.date_ord[day]))[0]
        self.mkt_level[day] = float(np.mean(self.matrix_spread(live, day))) if len(live) else np.nan

    # ---- per-query features -----------------------------------------------------------
    def features(self, bond_idx: np.ndarray, day: int, ref_day: int) -> pd.DataFrame:
        """Features for bonds valued on ``day`` with state as of end of ``ref_day``."""
        bond_idx = np.asarray(bond_idx, dtype=np.int64)
        n = len(bond_idx)
        ms = self.matrix_spread(bond_idx, day)
        out = {k: np.full(n, np.nan) for k in FEATURES}
        out["rating_ord"] = self.rating[bond_idx].astype(float)
        out["sector_code"] = self.sector[bond_idx].astype(float)
        out["tenor"] = np.maximum(self.mat_ord[bond_idx] - self.m.date_ord[day], 0) / 365.0
        out["coupon"] = self.coupon[bond_idx]
        out["freq"] = self.freq[bond_idx].astype(float)
        out["matrix_spread"] = ms
        out["matrix_scale"] = np.full(n, self.scale)
        lvl_now = self.mkt_level.get(ref_day, np.nan)
        lvl_5 = self._level_at(ref_day - 5)
        out["mkt_move_5d"] = np.full(n, lvl_now - lvl_5)
        for j, b in enumerate(bond_idx):
            st = self.state[b]
            if st.last_day >= 0:
                out["days_since_bond"][j] = day - st.last_day
                out["bond_last_resid"][j] = st.last_resid
                out["bond_ewma_resid"][j] = st.ewma_resid
                out["mkt_move_since_last"][j] = lvl_now - self._level_at(st.last_day)
            td = self.trade_days.get(int(b), ())
            out["n_trades_60d"][j] = sum(1 for x in td if x > day - 60)
            i = self.issuer[b]
            if self.iss_last_day[i] >= 0:
                out["days_since_issuer"][j] = day - self.iss_last_day[i]
                out["issuer_last_resid"][j] = self.iss_last_resid[i]
            out["pending_outlier"][j] = float(st.pending_day >= 0 and day - st.pending_day <= self.confirm_days)
        resid = np.where(np.isfinite(out["bond_ewma_resid"]), out["bond_ewma_resid"],
                         np.where(np.isfinite(out["issuer_last_resid"]), out["issuer_last_resid"], 0.0))
        out["anchor"] = ms + resid
        df = pd.DataFrame(out)
        df["tier"] = liquidity_tier(out["days_since_bond"])
        # Not a model input: used only by the "stale last trade" baseline.
        df["bond_last_spread"] = [self.state[b].last_spread for b in bond_idx]
        return df

    def _level_at(self, day: int) -> float:
        for k in range(day, day - 10, -1):
            if k in self.mkt_level:
                return self.mkt_level[k]
        return np.nan

    # ---- ingestion ---------------------------------------------------------------------
    def ingest(self, day: int, bond_idx: np.ndarray, spread_bps: np.ndarray, trade_ids=None) -> np.ndarray:
        """Ingest prints for ``day``; returns boolean 'flagged as outlier' per print."""
        flags = np.zeros(len(bond_idx), dtype=bool)
        ms = self.matrix_spread(bond_idx, day)
        expected = np.full(len(bond_idx), np.nan)
        for j, b in enumerate(bond_idx):
            st, i = self.state[int(b)], self.issuer[int(b)]
            prior = st.ewma_resid if np.isfinite(st.ewma_resid) else (
                self.iss_last_resid[i] if np.isfinite(self.iss_last_resid[i]) else 0.0)
            expected[j] = ms[j] + prior
        # Fat fingers are idiosyncratic; a systemic repricing moves the whole cross-section.
        # Remove today's median deviation so a market-wide shock is not mistaken for bad prints.
        # Stress is rating-dependent (BBB widens far more than AAA), so the systemic shift is
        # estimated per rating band, falling back to the whole cross-section, then to zero.
        dev = np.asarray(spread_bps, dtype=float) - expected
        fin = np.isfinite(dev)
        glob = float(np.median(dev[fin])) if fin.sum() >= 8 else 0.0
        band = self.rating[np.asarray(bond_idx, dtype=np.int64)] // 3
        day_shift = np.full(len(dev), glob)
        for k in np.unique(band):
            m = fin & (band == k)
            if m.sum() >= 5:
                day_shift[band == k] = float(np.median(dev[m]))
        for j, (b, s) in enumerate(zip(bond_idx, spread_bps)):
            b = int(b)
            st = self.state[b]
            i = self.issuer[b]
            tid = trade_ids[j] if trade_ids is not None else None
            if np.isfinite(ms[j]):
                has_hist = st.last_day >= 0
                if has_hist:
                    # Own residual memory already absorbs issuer dispersion; only bond-level noise
                    # and drift remain, and a stale reference widens tolerance ~ sqrt(time).
                    tol = max(self.outlier_floor, self.hist_mult * self.scale) * np.sqrt(1.0 + (day - st.last_day) / 20.0)
                else:  # first print: judged against the cross-sectional matrix dispersion
                    tol = max(2 * self.outlier_floor, 6.0 * self.scale)
                if abs(dev[j] - day_shift[j]) > tol:
                    confirmed = (st.pending_day >= 0 and day - st.pending_day <= self.confirm_days
                                 and abs(s - st.pending_spread) <= self.confirm_bps)
                    if not confirmed:
                        st.pending_spread, st.pending_day, st.pending_id = float(s), day, tid
                        flags[j] = True
                        continue
                    if st.pending_id is not None:
                        self.released_ids.add(st.pending_id)
            resid = s - ms[j] if np.isfinite(ms[j]) else np.nan
            st.pending_day, st.pending_spread, st.pending_id = -1, np.nan, None
            if np.isfinite(resid):
                st.ewma_resid = resid if not np.isfinite(st.ewma_resid) or st.last_day < 0 else 0.5 * resid + 0.5 * st.ewma_resid
                st.last_resid = resid
                st.last_spread = float(s)
                self.iss_last_resid[i] = resid
                self.iss_last_day[i] = day
            st.last_day = day
            self.trade_days[b].append(day)
            self.accepted.append((day, b, float(s)))
        return flags


def build_features(market: MarketData, warmup_days: int = 15, **kw) -> tuple[pd.DataFrame, pd.DataFrame, FeatureBuilder]:
    """Replay the market. Returns (per-trade features, as-of snapshot features, builder)."""
    fb = FeatureBuilder(market, **kw)
    tr = market.trades
    groups = {d: g for d, g in tr.groupby("day_idx", sort=True)}
    frames = []
    last_day = len(market.dates) - 1
    for day in range(last_day + 1):
        g = groups.get(day)
        if g is not None:
            b = g["bond_idx"].to_numpy()
            s_bps = g["spread"].to_numpy() * 1e4
            if day >= warmup_days and fb.beta is not None:
                f = fb.features(b, day, ref_day=day - 1)
                f.insert(0, "trade_id", g["trade_id"].to_numpy())
                f.insert(1, "day_idx", day)
                f.insert(2, "bond_idx", b)
                f["spread_bps"] = s_bps
                f["clean_price"] = g["clean_price"].to_numpy()
                frames.append(f)
            flags = fb.ingest(day, b, s_bps, g["trade_id"].to_numpy())
            if frames and day >= warmup_days and fb.beta is not None and frames[-1]["day_idx"].iloc[0] == day:
                frames[-1]["flagged_outlier"] = flags
        fb._refit(day)
    feats = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if "flagged_outlier" in feats:
        feats["flagged_outlier"] = feats["flagged_outlier"].fillna(False).astype(bool)
        feats["print_status"] = np.where(~feats["flagged_outlier"], "accepted",
                                         np.where(feats["trade_id"].isin(fb.released_ids), "suspicious_released",
                                                  "suspicious_rejected"))

    live = np.nonzero((fb.iss_ord <= market.date_ord[last_day]) & (fb.mat_ord > market.date_ord[last_day]))[0]
    snap = fb.features(live, last_day, ref_day=last_day)
    snap.insert(0, "bond_idx", live)
    snap.insert(1, "day_idx", last_day)
    return feats, snap, fb
