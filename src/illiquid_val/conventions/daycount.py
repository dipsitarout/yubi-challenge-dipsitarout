"""Day-count conventions.

Implements the conventions that appear on Indian and international corporate
bond term sheets. Reference values for the tests are taken from the ISDA 2006
definitions worked examples.
"""

from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    THIRTY_360 = "30/360"  # ISDA 30/360 "Bond Basis"
    THIRTY_E_360 = "30E/360"  # Eurobond basis

    @classmethod
    def parse(cls, value: "str | DayCount") -> "DayCount":
        if isinstance(value, DayCount):
            return value
        key = str(value).strip().upper().replace(" ", "")
        aliases = {
            "ACT/365F": cls.ACT_365F,
            "ACT/365FIXED": cls.ACT_365F,
            "ACT/365": cls.ACT_365F,
            "ACT/360": cls.ACT_360,
            "ACT/ACT-ISDA": cls.ACT_ACT_ISDA,
            "ACT/ACTISDA": cls.ACT_ACT_ISDA,
            "ACT/ACT": cls.ACT_ACT_ISDA,
            "ACT/ACT-ICMA": cls.ACT_ACT_ICMA,
            "ACT/ACTICMA": cls.ACT_ACT_ICMA,
            "30/360": cls.THIRTY_360,
            "30/360US": cls.THIRTY_360,
            "30E/360": cls.THIRTY_E_360,
        }
        if key not in aliases:
            raise ValueError(f"unknown day-count convention: {value!r}")
        return aliases[key]


def _days_in_year(year: int) -> int:
    return 366 if calendar.isleap(year) else 365


def thirty_360_days(d1: date, d2: date, european: bool) -> int:
    """Day count numerator for the 30/360 family."""
    dd1, dd2 = d1.day, d2.day
    if european:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    else:  # ISDA Bond Basis
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 == 30:
            dd2 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def year_fraction(
    start: date,
    end: date,
    dc: DayCount,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int | None = None,
) -> float:
    """Year fraction between ``start`` and ``end`` (``start <= end``).

    ``ref_start``/``ref_end``/``freq`` are required for ACT/ACT-ICMA and denote
    the (possibly notional) regular coupon period containing the accrual.
    """
    if end < start:
        raise ValueError(f"year_fraction requires start <= end, got {start} > {end}")
    if end == start:
        return 0.0
    days = (end - start).days
    if dc is DayCount.ACT_365F:
        return days / 365.0
    if dc is DayCount.ACT_360:
        return days / 360.0
    if dc is DayCount.THIRTY_360:
        return thirty_360_days(start, end, european=False) / 360.0
    if dc is DayCount.THIRTY_E_360:
        return thirty_360_days(start, end, european=True) / 360.0
    if dc is DayCount.ACT_ACT_ISDA:
        total = 0.0
        cur = start
        while cur.year < end.year:
            nxt = date(cur.year + 1, 1, 1)
            total += (nxt - cur).days / _days_in_year(cur.year)
            cur = nxt
        return total + (end - cur).days / _days_in_year(end.year)
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not freq:
            raise ValueError("ACT/ACT-ICMA needs ref_start, ref_end and freq > 0")
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise ValueError("ACT/ACT-ICMA reference period must be positive")
        return days / (freq * ref_days)
    raise ValueError(f"unsupported day count {dc}")  # pragma: no cover
