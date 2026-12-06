"""Calibrated uncertainty: Mondrian conformalized quantile regression + ACI.

Guarantees
----------
* **Split CQR** (Romano et al., 2019): with conformity score
  E = max(q_lo(x) - y, y - q_hi(x)) and threshold Q = the ceil((n+1)(1-a))-th
  smallest calibration score, P(y in [q_lo - Q, q_hi + Q]) >= 1 - a whenever
  calibration and test points are exchangeable. No distributional assumption.
* **Mondrian** (per liquidity tier): the same bound holds *conditionally* on
  each tier, so dark bonds cannot hide under-coverage behind liquid ones.
* **Adaptive Conformal Inference** (Gibbs & Candes, 2021): markets are not
  exchangeable over time. Online update a_{t+1} = a_t + gamma (a - err_t)
  gives |mean miscoverage - a| <= (max(a_1, 1 - a_1) + gamma) / (gamma T) for
  *any* sequence, adversarial included.
* **Price mapping**: price is strictly decreasing in spread, so
  y in [s_lo, s_hi] <=> P(y) in [P(s_hi), P(s_lo)]: coverage carries over exactly.
"""

from __future__ import annotations

import math

import numpy as np


def conformal_quantile(sorted_scores: np.ndarray, level: float) -> float:
    """Finite-sample-valid threshold: the ceil((n+1)*level)-th smallest score (inf if > n)."""
    n = len(sorted_scores)
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    k = math.ceil((n + 1) * level - 1e-12)
    if n == 0 or k > n:
        return math.inf
    return float(sorted_scores[k - 1])


def cqr_scores(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.maximum(lo - y, y - hi)


def group_parent(g: int) -> int | None:
    """Hierarchical Mondrian codes: tier-only groups are 0..9; tier x rating-band cells are 100 + 10*tier + band."""
    return (int(g) - 100) // 10 if int(g) >= 100 else None


class MondrianCQR:
    def __init__(self, min_group: int = 40):
        # Tiers with fewer scores fall back to the pooled (marginal) scores. If a requested level
        # needs k = ceil((n+1)*level) > n, the threshold is +inf: the honest answer is "unbounded".
        self.min_group = min_group
        self.global_scores = np.empty(0)
        self.group_scores: dict[int, np.ndarray] = {}

    def fit(self, lo, hi, y, groups) -> "MondrianCQR":
        s = cqr_scores(np.asarray(lo), np.asarray(hi), np.asarray(y))
        g = np.asarray(groups)
        self.global_scores = np.sort(s)
        self.group_scores = {int(k): np.sort(s[g == k]) for k in np.unique(g)}
        parents = np.array([-1 if group_parent(int(k)) is None else group_parent(int(k)) for k in g])
        for p_ in np.unique(parents[parents >= 0]):  # pooled parent cells, used as the first fallback
            self.group_scores.setdefault(int(p_), np.sort(s[parents == p_]))
        self._cache = {}
        return self

    def scores_for(self, group: int) -> np.ndarray:
        # fall back cell -> its liquidity tier -> pooled scores, whichever first has min_group scores
        g = int(group)
        while g is not None:
            sc = self.group_scores.get(g)
            if sc is not None and len(sc) >= self.min_group:
                return sc
            g = group_parent(g)
        return self.global_scores

    def threshold(self, group: int, level: float) -> float:
        key = (int(group), float(level))
        cache = self.__dict__.setdefault("_cache", {})
        if key not in cache:
            cache[key] = conformal_quantile(self.scores_for(group), level)
        return cache[key]

    def interval(self, lo, hi, groups, level) -> tuple[np.ndarray, np.ndarray]:
        """``level`` is a scalar or a per-row array of target coverage levels."""
        lo, hi, groups = np.asarray(lo, float), np.asarray(hi, float), np.asarray(groups)
        lv = np.broadcast_to(np.asarray(level, float), lo.shape)
        q = np.array([self.threshold(int(g), float(l)) for g, l in zip(groups, lv)]) if len(lo) else np.empty(0)
        return lo - q, hi + q


class AdaptiveConformal:
    """Per-(tier, level) online miscoverage tracking on top of a fitted MondrianCQR."""

    def __init__(self, cqr: MondrianCQR, levels, gamma: float = 0.005, level_bounds=(0.5, 0.999)):
        self.cqr, self.gamma, self.bounds = cqr, gamma, level_bounds
        self.levels = tuple(levels)
        self.alpha: dict[tuple[int, float], float] = {}

    def effective_level(self, group: int, level: float) -> float:
        a = self.alpha.get((int(group), level), 1.0 - level)
        return float(np.clip(1.0 - a, *self.bounds))

    def interval(self, lo, hi, groups, level):
        eff = np.array([self.effective_level(int(g), level) for g in np.asarray(groups)])
        return self.cqr.interval(lo, hi, groups, eff)

    def update(self, groups, level: float, miss: np.ndarray) -> None:
        for g, m in zip(np.asarray(groups), np.asarray(miss, dtype=float)):
            key = (int(g), level)
            a = self.alpha.get(key, 1.0 - level)
            self.alpha[key] = a + self.gamma * ((1.0 - level) - m)


class QuantileTracker:
    """Conformal quantile tracking (Angelopoulos, Candes & Tibshirani, 2023 - "Conformal PID", P-term).

    Tracks the score threshold itself rather than the level:  q <- q + eta * (err - alpha).
    Unlike ACI, q is not confined to the calibration-score range, so a regime shift never
    forces an unbounded interval. For scores bounded by B, the long-run miscoverage obeys
    |mean err - alpha| <= (B + eta) / (eta * T) for any (adversarial) sequence.

    q starts at the Mondrian CQR threshold; eta is ``lr`` times the tier's calibration
    score spread (inter-quantile range), so the step is in the units of the data.
    """

    def __init__(self, cqr: MondrianCQR, levels, lr: float = 2.0):
        self.cqr, self.lr = cqr, lr
        self.levels = tuple(levels)
        self.q: dict[tuple[int, float], float] = {}
        self.eta: dict[int, float] = {}

    def _init(self, group: int, level: float) -> None:
        key = (int(group), level)
        if key not in self.q:
            sc = self.cqr.scores_for(group)
            q0 = conformal_quantile(sc, level)
            if not math.isfinite(q0):
                q0 = float(sc[-1]) if len(sc) else 0.0
            self.q[key] = q0
            if int(group) not in self.eta:
                spread = float(np.subtract(*np.percentile(sc, [90, 10]))) if len(sc) else 1.0
                self.eta[int(group)] = self.lr * max(spread, 1e-6)

    def threshold(self, group: int, level: float) -> float:
        self._init(group, level)
        return self.q[(int(group), level)]

    def interval(self, lo, hi, groups, level):
        q = np.array([self.threshold(int(g), level) for g in np.asarray(groups)])
        return np.asarray(lo, float) - q, np.asarray(hi, float) + q

    def update(self, groups, level: float, miss) -> None:
        """One step per tier per *batch* (a trading day), driven by the batch miss rate.

        Stepping once per observation would make the effective step size scale with trading
        volume: at 10x volume a single stressed day applied hundreds of steps and blew the
        intervals out by ~10x. Batch-mean steps make the controller volume-invariant; the
        long-run bound then holds with T counted in batches.
        """
        groups = np.asarray(groups)
        miss = np.asarray(miss, dtype=float)
        for g in np.unique(groups):
            self._init(int(g), level)
            err = float(miss[groups == g].mean())
            self.q[(int(g), level)] += self.eta[int(g)] * (err - (1.0 - level))


def enforce_nesting(point: np.ndarray, bounds: list[tuple[np.ndarray, np.ndarray]]):
    """Make lo <= point <= hi and intervals nested by increasing level (only widens)."""
    out = []
    prev_lo, prev_hi = point.copy(), point.copy()
    for lo, hi in bounds:  # ascending levels
        lo = np.minimum(lo, prev_lo)
        hi = np.maximum(hi, prev_hi)
        out.append((lo, hi))
        prev_lo, prev_hi = lo, hi
    return out
