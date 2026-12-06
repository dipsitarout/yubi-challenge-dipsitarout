from datetime import date

import numpy as np
import pandas as pd
import pytest

from illiquid_val.conventions.daycount import DayCount
from illiquid_val.data.io import SchemaError, build_market
from illiquid_val.instruments.bond import Bond
from illiquid_val.pricing.cashflows import CashflowEngine
from illiquid_val.pricing.valuation import PricingContext


def _b(**kw):
    base = dict(bond_id="B", issuer_id="I", sector="NBFC", rating="A", issue_date=date(2020, 2, 29),
                maturity=date(2026, 2, 28), coupon=0.09, freq=1, day_count=DayCount.ACT_365F)
    base.update(kw)
    return Bond(**base)


def _ctx(b, settle, params=(0.07, 0, 0, 0, 1.5, 6.0)):
    return PricingContext.build(CashflowEngine([b]), np.array([params]), [0], [settle.toordinal()], [0])


def test_one_day_to_maturity_prices_and_solves():
    b = _b()  # matures Sat 2026-02-28 -> paid Fri 2026-02-27 (Modified Following)
    c = _ctx(b, date(2026, 2, 26))
    p = c.clean_from_spread(np.array([0.02]))[0]
    assert 99.9 < p < 100.1
    s, ok = c.spread_from_clean(np.array([p]))
    assert ok[0] and abs(s[0] - 0.02) < 1e-6  # ill-conditioned but still converges


def test_settlement_on_final_payment_date_spread_undefined_is_flagged():
    c = _ctx(_b(), date(2026, 2, 27))  # every flow at t=0: price is insensitive to spread
    s, ok = c.spread_from_clean(np.array([100.0]))
    assert not ok[0] and np.isnan(s[0])


def test_leap_day_issue_schedule():
    c = _ctx(_b(), date(2024, 2, 29))
    assert c.valid[0] and np.isfinite(c.batch.accrued[0])


def test_cumulative_bond_has_no_accrued_and_positive_clean():
    b = _b(freq=0, coupon=0.12, issue_date=date(2015, 1, 1), maturity=date(2035, 1, 1))
    c = _ctx(b, date(2030, 6, 1))
    assert c.batch.accrued[0] == 0.0
    assert c.clean_from_spread(np.array([0.05]))[0] > 0
    days = (date(2035, 1, 1) - date(2015, 1, 1)).days  # 7305: includes 5 leap days under ACT/365F
    assert c.batch.cf[0, 0] == pytest.approx(100 + 100 * 0.12 * days / 365, rel=1e-12)


def test_negative_rate_curve():
    c = _ctx(_b(), date(2023, 5, 1), params=(-0.01, -0.005, 0, 0, 1.5, 6.0))
    p = c.clean_from_spread(np.array([-0.002]))[0]
    s, ok = c.spread_from_clean(np.array([p]))
    assert ok[0] and abs(s[0] + 0.002) < 1e-10


def test_monthly_long_bond_many_flows():
    b = _b(freq=12, maturity=date(2050, 2, 28), day_count=DayCount.ACT_ACT_ICMA)
    c = _ctx(b, date(2021, 1, 15))
    assert c.batch.cf.shape[1] >= 349


def _mini_frames():
    bonds = pd.DataFrame([dict(bond_id="B1", issuer_id="I", sector="NBFC", rating="AA", issue_date="2020-01-01",
                               maturity="2030-01-01", coupon=0.08, freq=2, day_count="30/360")])
    days = pd.bdate_range("2024-01-01", periods=5)
    curve = pd.DataFrame([(d.date().isoformat(), t, 0.07) for d in days for t in (0.5, 1, 2, 5, 10)],
                         columns=["date", "tenor", "zero_yield"])
    trades = pd.DataFrame([dict(trade_id="T1", date="2024-01-02", bond_id="B1", clean_price=99.0)])
    return bonds, trades, curve


def test_missing_columns_raise_schema_error():
    bonds, trades, curve = _mini_frames()
    with pytest.raises(SchemaError):
        build_market(bonds.drop(columns="coupon"), trades, curve)
    with pytest.raises(SchemaError):
        build_market(bonds, trades.drop(columns="clean_price"), curve)


def test_all_bonds_invalid_raises():
    bonds, trades, curve = _mini_frames()
    bonds.loc[0, "rating"] = "XYZ"
    with pytest.raises(SchemaError):
        build_market(bonds, trades, curve)


def test_sparse_curve_day_carries_forward():
    bonds, trades, curve = _mini_frames()
    last = curve.date.max()
    curve = curve[~((curve.date == last) & (curve.tenor > 1))]  # only 2 points on last day
    m = build_market(bonds, trades, curve)
    np.testing.assert_allclose(m.curve_params[-1], m.curve_params[-2])


def test_bad_term_sheet_rows_quarantined_not_fatal():
    bonds, trades, curve = _mini_frames()
    bad = bonds.iloc[[0]].assign(bond_id="B2", maturity="2019-01-01")
    dup = bonds.iloc[[0]]
    m = build_market(pd.concat([bonds, bad, dup]), trades, curve)
    assert m.quality["rejections"] == {"bond:duplicate_id": 1, "bond:invalid_term_sheet": 1}
    assert len(m.bonds) == 1
