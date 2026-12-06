"""Coupon schedule generation and business-day adjustment.

Schedules are rolled backward from maturity (short front stub), honour the
end-of-month rule when the maturity is a month end, and adjust payment dates
(not accrual dates) with Modified Following over weekends plus an optional
holiday set.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable

VALID_FREQS = (0, 1, 2, 4, 12)


def is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, eom: bool = False) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    last = calendar.monthrange(year, month)[1]
    return date(year, month, last if eom else min(d.day, last))


def is_business_day(d: date, holidays: frozenset[date] = frozenset()) -> bool:
    return d.weekday() < 5 and d not in holidays


def adjust(d: date, rule: str = "MF", holidays: frozenset[date] = frozenset()) -> date:
    """Business-day adjustment: 'F' following, 'MF' modified following, 'U' none."""
    if rule == "U" or is_business_day(d, holidays):
        return d
    fwd = d
    while not is_business_day(fwd, holidays):
        fwd += timedelta(days=1)
    if rule == "F" or fwd.month == d.month:
        return fwd
    back = d
    while not is_business_day(back, holidays):
        back -= timedelta(days=1)
    return back


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date


def generate_schedule(
    issue: date,
    maturity: date,
    freq: int,
    rule: str = "MF",
    holidays: Iterable[date] = (),
) -> list[CouponPeriod]:
    if freq not in VALID_FREQS:
        raise ValueError(f"frequency must be one of {VALID_FREQS}, got {freq}")
    if maturity <= issue:
        raise ValueError("maturity must be after issue date")
    hol = frozenset(holidays)
    if freq == 0:
        return [CouponPeriod(issue, maturity, adjust(maturity, rule, hol), issue, maturity)]

    step = 12 // freq
    eom = is_month_end(maturity)
    unadjusted = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -step * k, eom)
        if d <= issue:
            break
        unadjusted.append(d)
        k += 1
    unadjusted.reverse()
    starts = [issue] + unadjusted[:-1]
    periods = []
    for s, e in zip(starts, unadjusted):
        ref_start = add_months(e, -step, eom) if s == issue else s
        periods.append(CouponPeriod(s, e, adjust(e, rule, hol), ref_start, e))
    return periods
