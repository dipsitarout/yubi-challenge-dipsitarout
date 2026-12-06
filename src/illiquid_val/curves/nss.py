"""Nelson-Siegel-Svensson risk-free zero curve.

Fitting is deterministic: decay parameters (tau1, tau2) are searched on a fixed
grid and, for each pair, the four betas are solved by linear least squares.
This avoids the local minima and seed dependence of a joint non-linear fit.
"""

from __future__ import annotations

import numpy as np

TAU1_GRID = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
TAU2_GRID = np.array([4.0, 6.0, 9.0, 13.0])


def _loadings(t: np.ndarray, tau1: np.ndarray, tau2: np.ndarray) -> tuple[np.ndarray, ...]:
    t = np.maximum(np.asarray(t, dtype=np.float64), 1e-10)
    x1, x2 = t / tau1, t / tau2
    f1 = -np.expm1(-x1) / x1
    f2 = f1 - np.exp(-x1)
    f3 = -np.expm1(-x2) / x2 - np.exp(-x2)
    return np.ones_like(f1), f1, f2, f3


def nss_zero(params: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Continuously compounded zero rate. ``params`` (..., 6) broadcasts against ``t``."""
    p = np.asarray(params, dtype=np.float64)
    b0, b1, b2, b3, tau1, tau2 = (p[..., i] for i in range(6))
    if np.ndim(t) > np.ndim(b0):
        b0, b1, b2, b3, tau1, tau2 = (v[..., None] for v in (b0, b1, b2, b3, tau1, tau2))
    l0, l1, l2, l3 = _loadings(t, tau1, tau2)
    return b0 * l0 + b1 * l1 + b2 * l2 + b3 * l3


def fit_nss(tenors: np.ndarray, zero_yields: np.ndarray) -> np.ndarray:
    tenors = np.asarray(tenors, dtype=np.float64)
    y = np.asarray(zero_yields, dtype=np.float64)
    mask = np.isfinite(tenors) & np.isfinite(y) & (tenors > 0)
    tenors, y = tenors[mask], y[mask]
    if len(tenors) < 4:
        raise ValueError("need at least 4 curve points to fit NSS")
    best, best_sse = None, np.inf
    for tau1 in TAU1_GRID:
        for tau2 in TAU2_GRID:
            if tau2 <= tau1:
                continue
            X = np.column_stack(_loadings(tenors, np.float64(tau1), np.float64(tau2)))
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            sse = float(np.sum((X @ beta - y) ** 2))
            if sse < best_sse - 1e-18:
                best_sse, best = sse, np.array([*beta, tau1, tau2])
    assert best is not None
    return best
