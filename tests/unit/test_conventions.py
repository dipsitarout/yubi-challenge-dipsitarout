from datetime import date

import pytest

from illiquid_val.conventions.daycount import DayCount, year_fraction
from illiquid_val.conventions.schedule import add_months, adjust, generate_schedule


# ISDA 2006 worked examples (Section 4.16) and standard 30/360 cases.
@pytest.mark.parametrize(
    "dc,start,end,expected",
    [
        (DayCount.ACT_ACT_ISDA, date(2003, 11, 1), date(2004, 5, 1), 61 / 365 + 121 / 366),
        (DayCount.ACT_ACT_ISDA, date(2004, 1, 1), date(2005, 1, 1), 1.0),
        (DayCount.ACT_ACT_ISDA, date(1999, 2, 1), date(1999, 7, 1), 150 / 365),
        (DayCount.ACT_365F, date(2020, 2, 28), date(2020, 3, 1), 2 / 365),
        (DayCount.ACT_360, date(2020, 1, 1), date(2020, 7, 1), 182 / 360),
        (DayCount.THIRTY_360, date(2007, 1, 31), date(2007, 2, 28), 28 / 360),
        (DayCount.THIRTY_360, date(2007, 1, 31), date(2007, 3, 31), 60 / 360),
        (DayCount.THIRTY_360, date(2007, 2, 28), date(2007, 3, 31), 33 / 360),
        (DayCount.THIRTY_E_360, date(2007, 2, 28), date(2007, 3, 31), 32 / 360),
        (DayCount.THIRTY_E_360, date(2007, 1, 31), date(2007, 3, 31), 60 / 360),
    ],
)
def test_reference_values(dc, start, end, expected):
    assert year_fraction(start, end, dc) == pytest.approx(expected, abs=1e-15)


def test_icma_regular_and_stub():
    assert year_fraction(date(2003, 11, 1), date(2004, 5, 1), DayCount.ACT_ACT_ICMA, date(2003, 11, 1), date(2004, 5, 1), 2) == 0.5
    # ISDA example: short first period 1999-02-01 -> 1999-07-01, notional period from 1998-07-01, annual.
    yf = year_fraction(date(1999, 2, 1), date(1999, 7, 1), DayCount.ACT_ACT_ICMA, date(1998, 7, 1), date(1999, 7, 1), 1)
    assert yf == pytest.approx(150 / 365, abs=1e-15)


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(date(2020, 1, 1), date(2020, 6, 1), DayCount.ACT_ACT_ICMA)


def test_reversed_dates_rejected_and_same_day_zero():
    with pytest.raises(ValueError):
        year_fraction(date(2021, 1, 2), date(2021, 1, 1), DayCount.ACT_365F)
    for dc in DayCount:
        assert year_fraction(date(2021, 1, 1), date(2021, 1, 1), dc, date(2020, 7, 1), date(2021, 1, 1), 2) == 0.0


@pytest.mark.parametrize("alias,dc", [("act/365", DayCount.ACT_365F), ("30/360 US", DayCount.THIRTY_360),
                                      ("ACT/ACT", DayCount.ACT_ACT_ISDA), ("act/act-icma", DayCount.ACT_ACT_ICMA)])
def test_parse_aliases(alias, dc):
    assert DayCount.parse(alias) is dc


def test_parse_unknown():
    with pytest.raises(ValueError):
        DayCount.parse("BUS/252x")


def test_add_months_eom():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2023, 2, 28), 1, eom=True) == date(2023, 3, 31)
    assert add_months(date(2023, 2, 28), 1, eom=False) == date(2023, 3, 28)


def test_business_day_adjustment():
    sat = date(2024, 8, 31)  # Saturday, month end
    assert adjust(sat, "F") == date(2024, 9, 2)
    assert adjust(sat, "MF") == date(2024, 8, 30)  # following would cross month -> preceding
    assert adjust(date(2024, 6, 15), "MF") == date(2024, 6, 17)
    assert adjust(sat, "U") == sat
    hol = frozenset({date(2024, 9, 2)})
    assert adjust(date(2024, 9, 1), "F", hol) == date(2024, 9, 3)


def test_schedule_regular_semiannual():
    p = generate_schedule(date(2020, 3, 15), date(2025, 3, 15), 2)
    assert len(p) == 10
    assert p[0].accrual_start == date(2020, 3, 15) and p[0].ref_start == date(2020, 3, 15)
    assert all(a.accrual_end == b.accrual_start for a, b in zip(p, p[1:]))
    assert p[-1].accrual_end == date(2025, 3, 15)


def test_schedule_short_front_stub_and_eom():
    p = generate_schedule(date(2020, 5, 10), date(2023, 6, 30), 2)
    assert p[0].accrual_start == date(2020, 5, 10)
    assert p[0].accrual_end == date(2020, 6, 30)
    assert p[0].ref_start == date(2019, 12, 31)  # notional regular period, EOM rule
    assert [x.accrual_end for x in p[1:3]] == [date(2020, 12, 31), date(2021, 6, 30)]


def test_schedule_zero_coupon_and_bad_inputs():
    p = generate_schedule(date(2020, 1, 1), date(2027, 1, 1), 0)
    assert len(p) == 1
    with pytest.raises(ValueError):
        generate_schedule(date(2020, 1, 1), date(2027, 1, 1), 3)
    with pytest.raises(ValueError):
        generate_schedule(date(2020, 1, 1), date(2020, 1, 1), 2)
