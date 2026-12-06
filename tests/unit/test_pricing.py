import math
from datetime import date

import numpy as np
import pytest

from illiquid_val.conventions.daycount import DayCount
from illiquid_val.curves.nss import fit_nss, nss_zero
from illiquid_val.instruments.bond import Bond, TermSheetError
from illiquid_val.pricing.cashflows import CashflowEngine
from illiquid_val.pricing.valuation import PricingContext

FLAT = np.array([0.07, 0.0, 0.0, 0.0, 1.0, 5.0])  # flat 7% continuous curve


def ctx_for(bonds, settles, params=FLAT):
    eng = CashflowEngine(bonds)
    n = len(settles)
    return PricingContext.build(eng, np.tile(params, (n, 1)), list(range(n)) if len(bonds) == n else [0] * n,
                                [s.toordinal() for s in settles], list(range(n)))


def bond(**kw):
    base = dict(bond_id="B", issuer_id="I", sector="NBFC", rating="AA", issue_date=date(2020, 3, 15),
                maturity=date(2030, 3, 15), coupon=0.08, freq=2, day_count=DayCount.THIRTY_360)
    base.update(kw)
    return Bond(**base)


def test_zero_coupon_closed_form():
    z = bond(coupon=0.0, freq=0, day_count=DayCount.ACT_365F)
    settle = date(2024, 3, 15)
    c = ctx_for([z], [settle])
    T = (date(2030, 3, 15) - settle).days / 365
    s = 0.02
    assert c.clean_from_spread(np.array([s]))[0] == pytest.approx(100 * math.exp(-(0.07 + s) * T), rel=1e-13)


def test_accrued_30_360():
    b = bond()
    c = ctx_for([b], [date(2024, 6, 15)])  # 90 days of 30/360 since 2024-03-15
    assert c.batch.accrued[0] == pytest.approx(100 * 0.08 * 90 / 360, abs=1e-12)


def test_accrued_zero_on_coupon_date_and_ex_coupon_negative():
    assert ctx_for([bond()], [date(2024, 9, 15)]).batch.accrued[0] == 0.0
    b = bond(ex_coupon_days=7)
    c = ctx_for([b], [date(2024, 9, 10)])  # 5 days before coupon: ex
    assert c.batch.accrued[0] == pytest.approx(-100 * 0.08 * 5 / 360, abs=1e-12)
    c_cum = ctx_for([b], [date(2024, 9, 1)])
    # ex-coupon: the next coupon is stripped from the buyer's flows
    assert c.batch.cf[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert c_cum.batch.cf[0, 0] == pytest.approx(4.0, abs=1e-12)


def test_round_trips_spread_and_yield():
    bonds = [bond(), bond(bond_id="Z", coupon=0, freq=0, day_count=DayCount.ACT_365F),
             bond(bond_id="M", freq=12, day_count=DayCount.ACT_ACT_ICMA)]
    settle = [date(2024, 5, 7)] * 3
    c = ctx_for(bonds, settle)
    s = np.array([0.012, 0.035, 0.0005])
    px = c.clean_from_spread(s)
    s2, ok = c.spread_from_clean(px)
    assert ok.all()
    np.testing.assert_allclose(s2, s, atol=1e-11)
    y = c.ytm_from_clean(px)
    assert np.all(np.isfinite(y))
    from illiquid_val.pricing.pricer import dirty_from_yield
    np.testing.assert_allclose(dirty_from_yield(c.batch.cf, c.batch.t, y, c.freq), px + c.batch.accrued, rtol=1e-11)


def test_infeasible_price_flagged_not_crashing():
    c = ctx_for([bond()], [date(2024, 5, 7)])
    s, ok = c.spread_from_clean(np.array([10_000.0]))
    assert not ok[0] and np.isnan(s[0])


def test_settlement_outside_life_invalid():
    c = ctx_for([bond(), bond()], [date(2019, 1, 1), date(2030, 3, 15)])
    assert not c.valid.any()
    assert np.isnan(c.clean_from_spread(np.array([0.01, 0.01]))).all()


def test_nss_fit_recovers_params_and_short_end_limit():
    p = np.array([0.071, -0.007, 0.008, 0.006, 1.5, 6.0])
    t = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 30])
    np.testing.assert_allclose(fit_nss(t, nss_zero(p, t)), p, atol=1e-10)
    assert nss_zero(p, np.array([0.0]))[0] == pytest.approx(p[0] + p[1], abs=1e-9)
    with pytest.raises(ValueError):
        fit_nss(t[:3], nss_zero(p, t[:3]))


@pytest.mark.parametrize("kw", [dict(rating="ZZZ"), dict(freq=3), dict(coupon=-0.01), dict(coupon=float("nan")),
                                dict(maturity=date(2019, 1, 1)), dict(face=0.0), dict(ex_coupon_days=40)])
def test_term_sheet_validation(kw):
    with pytest.raises(TermSheetError):
        bond(**kw)
