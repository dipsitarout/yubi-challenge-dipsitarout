"""Property-based invariant tests (Hypothesis): every case is randomly generated."""

from datetime import date, timedelta

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from illiquid_val.conventions.daycount import DayCount, year_fraction
from illiquid_val.instruments.bond import RATING_SCALE, Bond
from illiquid_val.pricing.cashflows import CashflowEngine
from illiquid_val.pricing.valuation import PricingContext
from illiquid_val.uncertainty.conformal import AdaptiveConformal, MondrianCQR

dates = st.dates(min_value=date(1990, 1, 1), max_value=date(2060, 12, 31))
SET = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@SET
@given(a=dates, b=dates, c=dates, dc=st.sampled_from([DayCount.ACT_365F, DayCount.ACT_360, DayCount.ACT_ACT_ISDA]))
def test_year_fraction_additive_and_nonnegative(a, b, c, dc):
    a, b, c = sorted([a, b, c])
    ab, bc, ac = year_fraction(a, b, dc), year_fraction(b, c, dc), year_fraction(a, c, dc)
    assert ab >= 0 and bc >= 0
    assert abs(ab + bc - ac) < 1e-12


@st.composite
def bonds_and_settle(draw):
    issue = draw(st.dates(min_value=date(2005, 1, 1), max_value=date(2030, 1, 1)))
    days = draw(st.integers(min_value=30, max_value=30 * 365))
    mat = issue + timedelta(days=days)
    freq = draw(st.sampled_from([0, 1, 2, 4, 12]))
    b = Bond("X", "I", "S", draw(st.sampled_from(RATING_SCALE)), issue, mat,
             draw(st.floats(min_value=0.0, max_value=0.2)), freq, draw(st.sampled_from(list(DayCount))),
             100.0, draw(st.sampled_from([0, 7, 15])) if freq else 0)
    settle = issue + timedelta(days=draw(st.integers(min_value=0, max_value=days - 1)))
    return b, settle


def _ctx(b, settle, params):
    return PricingContext.build(CashflowEngine([b]), params[None, :], [0], [settle.toordinal()], [0])


curve = st.tuples(st.floats(-0.01, 0.12), st.floats(-0.03, 0.03), st.floats(-0.03, 0.03), st.floats(-0.03, 0.03))


@SET
@given(bs=bonds_and_settle(), cp=curve, s1=st.floats(-0.02, 0.5), ds=st.floats(1e-5, 0.3))
def test_price_strictly_decreasing_in_spread_and_round_trip(bs, cp, s1, ds):
    b, settle = bs
    c = _ctx(b, settle, np.array([*cp, 1.5, 6.0]))
    assert c.valid[0]
    p1, p2 = c.clean_from_spread(np.array([s1]))[0], c.clean_from_spread(np.array([s1 + ds]))[0]
    if np.any(c.batch.t[0][c.batch.cf[0] > 0] > 0):
        assert p2 < p1
        s_back, ok = c.spread_from_clean(np.array([p1]))
        assert ok[0] and abs(s_back[0] - s1) < 1e-8


@SET
@given(bs=bonds_and_settle())
def test_cashflows_positive_and_accrued_bounded(bs):
    b, settle = bs
    c = _ctx(b, settle, np.array([0.07, 0, 0, 0, 1.5, 6.0]))
    cf = c.batch.cf[0]
    assert np.all(cf >= -1e-12)
    assert cf.sum() >= b.face - 1e-9  # principal always returned
    # |accrued| never exceeds one coupon period's worth (ACT/360 on a 31-day month = 1.033x of 1/12)
    if b.freq:
        assert abs(c.batch.accrued[0]) <= b.face * b.coupon * (1.0 / b.freq) * 1.04 + 1e-9


@SET
@given(lo=st.floats(-200, 800), w=st.floats(0, 500), mid_frac=st.floats(0, 1), bs=bonds_and_settle())
def test_price_interval_mapping_preserves_order_and_membership(lo, w, mid_frac, bs):
    b, settle = bs
    c = _ctx(b, settle, np.array([0.07, 0, 0, 0, 1.5, 6.0]))
    hi, mid = lo + w, lo + mid_frac * w
    p_hi, p_mid, p_lo = (c.clean_from_spread(np.array([x / 1e4]))[0] for x in (lo, mid, hi))
    assert p_lo <= p_mid + 1e-12 <= p_hi + 2e-12


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), alpha=st.sampled_from([0.05, 0.1, 0.2]))
def test_split_cqr_marginal_coverage_on_exchangeable_data(seed, alpha):
    """Deliberately miscalibrated base quantiles; CQR must still hit 1 - alpha on average."""
    rng = np.random.default_rng(seed)
    n_cal, n_test, trials = 200, 200, 40
    covs = []
    for _ in range(trials):
        x = rng.uniform(0, 3, n_cal + n_test)
        y = x + rng.standard_t(3, n_cal + n_test) * (0.2 + x)  # heavy tails, heteroskedastic
        lo, hi = x - 0.3, x + 0.3  # wrong on purpose
        cqr = MondrianCQR().fit(lo[:n_cal], hi[:n_cal], y[:n_cal], np.zeros(n_cal, int))
        l, h = cqr.interval(lo[n_cal:], hi[n_cal:], np.zeros(n_test, int), 1 - alpha)
        covs.append(np.mean((y[n_cal:] >= l) & (y[n_cal:] <= h)))
    m = float(np.mean(covs))
    se = np.sqrt((1 - alpha) * alpha / (n_test * trials)) + 0.01
    upper = 1 - alpha + 1 / (n_cal + 1)
    assert 1 - alpha - 3 * se <= m <= upper + 3 * se


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10_000), gamma=st.sampled_from([0.005, 0.01, 0.05]))
def test_aci_long_run_bound_under_adversarial_shift(seed, gamma):
    """Gibbs & Candes bound: |avg miss - alpha| <= (max(a1, 1-a1) + gamma) / (gamma T), any sequence."""
    rng = np.random.default_rng(seed)
    cal = rng.normal(size=500)
    cqr = MondrianCQR().fit(np.zeros(500), np.zeros(500), cal, np.zeros(500, int))
    level = 0.9
    aci = AdaptiveConformal(cqr, [level], gamma=gamma, level_bounds=(1e-6, 1 - 1e-6))
    T = 4000
    misses = []
    for t in range(T):
        scale = 1.0 if t < 1000 else (4.0 if t < 2500 else 0.3)  # adversarial regime switches
        y = rng.normal() * scale
        lo, hi = aci.interval(np.zeros(1), np.zeros(1), np.zeros(1, int), level)
        miss = bool(y < lo[0] or y > hi[0])
        misses.append(miss)
        aci.update([0], level, [miss])
    bound = (max(0.1, 0.9) + gamma) / (gamma * T)
    assert abs(np.mean(misses) - 0.1) <= bound + 1e-9


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10_000), lr=st.sampled_from([0.05, 0.25, 1.0]))
def test_quantile_tracking_long_run_bound_and_always_finite(seed, lr):
    """Angelopoulos et al. 2023, Prop. 1: scores in [0, B] => |avg miss - alpha| <= (B + eta) / (eta T)."""
    from illiquid_val.uncertainty.conformal import QuantileTracker

    rng = np.random.default_rng(seed)
    cal = rng.normal(size=500)
    cqr = MondrianCQR().fit(np.zeros(500), np.zeros(500), cal, np.zeros(500, int))
    level = 0.9
    qt = QuantileTracker(cqr, [level], lr=lr)
    T, misses, max_score = 4000, [], 0.0
    q0 = qt.threshold(0, level)
    for t in range(T):
        scale = 1.0 if t < 1000 else (6.0 if t < 2500 else 0.3)  # adversarial regime switches
        y = rng.normal() * scale
        lo, hi = qt.interval(np.zeros(1), np.zeros(1), np.zeros(1, int), level)
        assert np.isfinite(lo[0]) and np.isfinite(hi[0])
        miss = bool(y < lo[0] or y > hi[0])
        misses.append(miss)
        max_score = max(max_score, abs(y))
        qt.update([0], level, [miss])
    eta = qt.eta[0]
    B = max(max_score, q0)
    assert abs(np.mean(misses) - 0.1) <= (B + eta) / (eta * T) + 1e-9
