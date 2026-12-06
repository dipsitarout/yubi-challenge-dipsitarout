import math

import numpy as np
import pytest

from illiquid_val.uncertainty.conformal import AdaptiveConformal, MondrianCQR, conformal_quantile, enforce_nesting


def test_conformal_quantile_index():
    s = np.arange(1, 20, dtype=float)  # n = 19
    assert conformal_quantile(s, 0.9) == 18.0  # ceil(20*0.9) = 18th smallest
    assert conformal_quantile(s, 0.5) == 10.0
    assert conformal_quantile(s, 0.99) == math.inf  # ceil(20*.99)=20 > n
    assert conformal_quantile(np.empty(0), 0.9) == math.inf
    with pytest.raises(ValueError):
        conformal_quantile(s, 1.0)


def test_mondrian_small_group_falls_back_to_global():
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    g = np.r_[np.zeros(490, int), np.ones(10, int)]
    cqr = MondrianCQR(min_group=40).fit(np.full(500, -1.0), np.full(500, 1.0), y, g)
    assert cqr.threshold(1, 0.9) == cqr.threshold(99, 0.9) == conformal_quantile(cqr.global_scores, 0.9)
    assert cqr.threshold(0, 0.9) == conformal_quantile(cqr.group_scores[0], 0.9)


def test_threshold_monotone_in_level():
    rng = np.random.default_rng(1)
    cqr = MondrianCQR().fit(np.zeros(300), np.zeros(300), rng.normal(size=300), np.zeros(300, int))
    th = [cqr.threshold(0, lv) for lv in np.linspace(0.5, 0.99, 30)]
    assert all(a <= b for a, b in zip(th, th[1:]))


def test_enforce_nesting():
    point = np.array([0.0, 5.0])
    raw = [(np.array([-1.0, 6.0]), np.array([1.0, 7.0])), (np.array([-0.5, 4.0]), np.array([0.5, 8.0]))]
    (l1, h1), (l2, h2) = enforce_nesting(point, raw)
    assert np.all(l1 <= point) and np.all(point <= h1)
    assert np.all(l2 <= l1) and np.all(h2 >= h1)


def test_aci_widens_after_misses_and_narrows_after_hits():
    cqr = MondrianCQR().fit(np.zeros(200), np.zeros(200), np.random.default_rng(2).normal(size=200), np.zeros(200, int))
    aci = AdaptiveConformal(cqr, [0.9], gamma=0.05)
    base = aci.effective_level(0, 0.9)
    aci.update([0] * 5, 0.9, [True] * 5)
    assert aci.effective_level(0, 0.9) > base
    for _ in range(50):
        aci.update([0], 0.9, [False])
    assert aci.effective_level(0, 0.9) < base


def test_mondrian_hierarchical_fallback_cell_to_tier_to_global():
    import numpy as np
    from illiquid_val.uncertainty.conformal import MondrianCQR
    rng = np.random.default_rng(0)
    # tier 1 x band 2 (code 112) is tiny; tier 1 overall (codes 110 + 112) is large; tier 3 cell is tiny and alone
    groups = np.array([110] * 200 + [112] * 5 + [130] * 5)
    y = rng.normal(0, 1, len(groups))
    y[groups == 110] *= 5.0
    c = MondrianCQR(min_group=40).fit(np.zeros_like(y), np.zeros_like(y), y, groups)
    assert len(c.scores_for(110)) == 200                        # own cell
    assert len(c.scores_for(112)) == 205                        # falls back to its tier (1)
    assert len(c.scores_for(130)) == len(groups)                # tier 3 too small -> pooled scores
