"""Fixed-rate bond term sheet with strict validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from ..conventions.daycount import DayCount
from ..conventions.schedule import VALID_FREQS

# Domestic (CRISIL/ICRA/CARE style) long-term rating scale, best to worst.
RATING_SCALE: tuple[str, ...] = (
    "AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-", "B",
)
RATING_ORDINAL = {r: i for i, r in enumerate(RATING_SCALE)}


class TermSheetError(ValueError):
    """Raised when a term sheet violates a hard contractual/convention rule."""


@dataclass(frozen=True, slots=True)
class Bond:
    bond_id: str
    issuer_id: str
    sector: str
    rating: str
    issue_date: date
    maturity: date
    coupon: float  # annual rate in decimal, e.g. 0.0875
    freq: int  # 0 = single payment at maturity (zero / cumulative)
    day_count: DayCount
    face: float = 100.0
    ex_coupon_days: int = 0

    def __post_init__(self) -> None:
        errs = []
        if not self.bond_id:
            errs.append("empty bond_id")
        if self.rating not in RATING_ORDINAL:
            errs.append(f"unknown rating {self.rating!r}")
        if self.freq not in VALID_FREQS:
            errs.append(f"freq {self.freq} not in {VALID_FREQS}")
        if not (isinstance(self.coupon, (int, float)) and math.isfinite(self.coupon)) or not 0 <= self.coupon < 0.5:
            errs.append(f"coupon {self.coupon} outside [0, 0.5)")
        if not (math.isfinite(self.face) and self.face > 0):
            errs.append(f"face {self.face} must be positive")
        if self.maturity <= self.issue_date:
            errs.append("maturity must be after issue date")
        if not 0 <= self.ex_coupon_days <= 31:
            errs.append("ex_coupon_days must be within [0, 31]")
        if not isinstance(self.day_count, DayCount):
            errs.append("day_count must be a DayCount")
        if errs:
            raise TermSheetError(f"{self.bond_id}: " + "; ".join(errs))

    @property
    def rating_ordinal(self) -> int:
        return RATING_ORDINAL[self.rating]

    @property
    def effective_day_count(self) -> DayCount:
        # ICMA is only defined relative to a regular coupon frequency.
        if self.freq == 0 and self.day_count is DayCount.ACT_ACT_ICMA:
            return DayCount.ACT_ACT_ISDA
        return self.day_count

    def tenor(self, asof: date) -> float:
        return max((self.maturity - asof).days, 0) / 365.0
