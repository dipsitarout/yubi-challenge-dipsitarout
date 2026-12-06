"""Vectorised price <-> spread <-> yield transforms.

Valuation model: dirty = sum_i CF_i * exp(-(z(t_i) + s) * t_i), with z the NSS
risk-free zero curve and s the constant Z-spread (continuous compounding).

Because every cash flow is positive and has t_i >= 0, dirty price is *strictly
decreasing* in s whenever at least one flow has t_i > 0. This monotonicity is
the bridge that lets a calibrated spread interval be mapped into a price
interval with identical coverage (see uncertainty.conformal).
"""

from __future__ import annotations

import numpy as np

SPREAD_BRACKET = (-0.10, 2.00)  # -1000bp .. +20000bp
YIELD_BRACKET = (-0.20, 3.00)


def dirty_from_spread(cf: np.ndarray, t: np.ndarray, z: np.ndarray, s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    return np.sum(cf * np.exp(-(z + s[:, None]) * t), axis=1)


def spread_dv01(cf: np.ndarray, t: np.ndarray, z: np.ndarray, s: np.ndarray) -> np.ndarray:
    """-dP/ds per 1bp (positive number)."""
    return np.sum(cf * t * np.exp(-(z + np.asarray(s)[:, None]) * t), axis=1) * 1e-4


def _safeguarded_newton(f_and_df, target: np.ndarray, lo0: float, hi0: float, x0: float, tol: float, maxiter: int):
    """Solve decreasing g(x) = target elementwise; Newton with bisection fallback.

    Returns (x, ok). ``ok`` is False if the root is not bracketed or the price is
    insensitive to x (all flows at t=0).
    """
    n = len(target)
    lo = np.full(n, lo0)
    hi = np.full(n, hi0)
    g_lo, _ = f_and_df(lo)
    g_hi, _ = f_and_df(hi)
    ok = (g_lo >= target) & (g_hi <= target) & np.isfinite(target) & (g_lo > g_hi)
    x = np.where(ok, x0, np.nan)
    active = ok.copy()
    scale = np.maximum(np.abs(target), 1.0)
    for _ in range(maxiter):
        if not active.any():
            break
        g, dg = f_and_df(np.where(active, x, x0))
        resid = g - target
        done = np.abs(resid) <= tol * scale
        active &= ~done
        # tighten bracket (g decreasing): resid > 0 => x too small
        lo = np.where(active & (resid > 0), x, lo)
        hi = np.where(active & (resid < 0), x, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = x - resid / dg
        bad = ~np.isfinite(step) | (step <= lo) | (step >= hi)
        x = np.where(active, np.where(bad, 0.5 * (lo + hi), step), x)
        active &= (hi - lo) > 1e-15
    return x, ok


def spread_from_dirty(cf, t, z, dirty, tol: float = 1e-12, maxiter: int = 100):
    dirty = np.asarray(dirty, dtype=np.float64)
    disc_base = cf * np.exp(-z * t)

    def fd(s):
        e = disc_base * np.exp(-s[:, None] * t)
        return e.sum(1), -(e * t).sum(1)

    return _safeguarded_newton(fd, dirty, *SPREAD_BRACKET, x0=0.01, tol=tol, maxiter=maxiter)


def dirty_from_yield(cf, t, y, freq: np.ndarray) -> np.ndarray:
    """Yield quoted with compounding ``freq`` (zero-coupon / cumulative => annual)."""
    f = np.where(np.asarray(freq) > 0, freq, 1).astype(np.float64)[:, None]
    y = np.asarray(y, dtype=np.float64)[:, None]
    return np.sum(cf * (1.0 + y / f) ** (-f * t), axis=1)


def yield_from_dirty(cf, t, dirty, freq: np.ndarray, tol: float = 1e-12, maxiter: int = 100):
    f = np.where(np.asarray(freq) > 0, freq, 1).astype(np.float64)[:, None]

    def fd(y):
        base = 1.0 + y[:, None] / f
        with np.errstate(invalid="ignore", divide="ignore"):
            v = cf * base ** (-f * t)
            return v.sum(1), (-(cf * t) * base ** (-f * t - 1)).sum(1)

    return _safeguarded_newton(fd, np.asarray(dirty, dtype=np.float64), *YIELD_BRACKET, x0=0.07, tol=tol, maxiter=maxiter)
