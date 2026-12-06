"""Micro-benchmarks for the pricing kernel and single-bond valuation latency."""

from __future__ import annotations

import time

import numpy as np

from ..data.market import MarketData
from ..pricing.pricer import dirty_from_spread, spread_from_dirty


def _pctl(xs, p):
    return float(np.percentile(np.asarray(xs) * 1e6, p))  # microseconds


def pricing_kernel(market: MarketData, n: int = 50_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    last = len(market.dates) - 1
    live = [i for i, b in enumerate(market.bonds) if b.issue_date <= market.dates[last] < b.maturity]
    idx = rng.choice(live, size=n)
    ctx = market.context(idx, np.full(n, last))
    s = rng.uniform(0.005, 0.05, n)
    cf, t, z = ctx.batch.cf, ctx.batch.t, ctx.z

    t0 = time.perf_counter()
    dirty = dirty_from_spread(cf, t, z, s)
    t_price = time.perf_counter() - t0
    t0 = time.perf_counter()
    s_back, ok = spread_from_dirty(cf, t, z, dirty)
    t_solve = time.perf_counter() - t0

    # Scalar (row-at-a-time) baseline on a subsample, to quantify vectorisation speed-up.
    m = 2000
    t0 = time.perf_counter()
    for j in range(m):
        dirty_from_spread(cf[j : j + 1], t[j : j + 1], z[j : j + 1], s[j : j + 1])
    t_scalar = (time.perf_counter() - t0) / m * n
    return {
        "n_queries": n,
        "max_cashflows_per_bond": int(cf.shape[1]),
        "price_from_spread_per_s": n / t_price,
        "spread_from_price_per_s": n / t_solve,
        "solver_converged_frac": float(ok.mean()),
        "roundtrip_max_abs_err_bps": float(np.nanmax(np.abs(s_back - s)) * 1e4),
        "vectorised_speedup_vs_scalar": t_scalar / t_price,
    }


def single_bond_latency(market: MarketData, result, repeats: int = 200, seed: int = 0) -> dict:
    """End-to-end latency to value one bond from features (model + conformal + price)."""
    from ..pipeline import Valuer

    snap_feats = result.snap_features
    valuer: Valuer = result.valuer
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(snap_feats), repeats)
    lat = []
    for r in rows:
        f = snap_feats.iloc[[r]]
        t0 = time.perf_counter()
        mid, bounds, _ = valuer.spread_intervals(f)
        ctx = market.context(f.bond_idx.to_numpy(), f.day_idx.to_numpy())
        ctx.clean_from_spread(mid / 1e4)
        for lo, hi in bounds:
            ctx.clean_from_spread(np.clip(hi, -999, 19999) / 1e4)
            ctx.clean_from_spread(np.clip(lo, -999, 19999) / 1e4)
        lat.append(time.perf_counter() - t0)
    return {"repeats": repeats, "p50_us": _pctl(lat, 50), "p95_us": _pctl(lat, 95), "p99_us": _pctl(lat, 99)}
