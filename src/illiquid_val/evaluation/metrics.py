"""Scoring rules for point estimates and prediction intervals."""

from __future__ import annotations

import numpy as np


def coverage(y, lo, hi) -> float:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi))) if len(y) else float("nan")


def mean_width(lo, hi) -> float:
    w = np.asarray(hi) - np.asarray(lo)
    w = w[np.isfinite(w)]
    return float(np.mean(w)) if len(w) else float("nan")


def winkler(y, lo, hi, alpha: float) -> float:
    """Interval score (Gneiting & Raftery 2007): width + (2/alpha) * exceedance. Lower is better."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    s = (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)
    return float(np.mean(s)) if len(y) else float("nan")


def point_errors(y, yhat) -> dict:
    e = np.asarray(y) - np.asarray(yhat)
    e = e[np.isfinite(e)]
    if not len(e):
        return {"n": 0}
    return {
        "n": int(len(e)),
        "mae": float(np.mean(np.abs(e))),
        "median_ae": float(np.median(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "bias": float(np.mean(e)),
    }


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% binomial CI for an empirical coverage rate (used to judge 'is this calibrated?')."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))
