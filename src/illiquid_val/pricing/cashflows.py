"""Cash-flow engine: per-bond schedules precomputed once, sliced per settlement.

All dates are handled as proleptic ordinals (``date.toordinal()``) inside numpy
so that thousands of (bond, settlement) queries can be assembled into padded
matrices and priced in a single vectorised pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from ..conventions.daycount import year_fraction
from ..conventions.schedule import generate_schedule
from ..instruments.bond import Bond


@dataclass(frozen=True)
class BondSchedule:
    accr_start: np.ndarray  # int64 ordinals, unadjusted
    accr_end: np.ndarray  # int64 ordinals, unadjusted
    pay: np.ndarray  # int64 ordinals, business-day adjusted
    ref_start: np.ndarray
    ref_end: np.ndarray
    coupon_amt: np.ndarray  # float64 per face
    principal: np.ndarray  # float64


@dataclass(frozen=True)
class CashflowBatch:
    cf: np.ndarray  # (N, M) amounts; zero padded
    t: np.ndarray  # (N, M) ACT/365F year times from settlement
    accrued: np.ndarray  # (N,)
    valid: np.ndarray  # (N,) bool: settlement inside [issue, maturity)


def build_schedule(bond: Bond) -> BondSchedule:
    dc = bond.effective_day_count
    freq = bond.freq if bond.freq else None
    periods = generate_schedule(bond.issue_date, bond.maturity, bond.freq)
    amts = np.array(
        [
            bond.face * bond.coupon * year_fraction(p.accrual_start, p.accrual_end, dc, p.ref_start, p.ref_end, freq)
            for p in periods
        ],
        dtype=np.float64,
    )
    principal = np.zeros(len(periods))
    principal[-1] = bond.face
    o = lambda attr: np.array([getattr(p, attr).toordinal() for p in periods], dtype=np.int64)  # noqa: E731
    return BondSchedule(o("accrual_start"), o("accrual_end"), o("payment_date"), o("ref_start"), o("ref_end"), amts, principal)


class CashflowEngine:
    def __init__(self, bonds: Sequence[Bond]):
        self.bonds = list(bonds)
        self.schedules = [build_schedule(b) for b in self.bonds]

    def _row(self, i: int, settle: int) -> tuple[np.ndarray, np.ndarray, float] | None:
        bond, s = self.bonds[i], self.schedules[i]
        if settle < s.accr_start[0] or settle >= s.accr_end[-1]:
            return None
        k = int(np.searchsorted(s.accr_end, settle, side="right"))  # first period with accr_end > settle
        cf = s.coupon_amt[k:] + s.principal[k:]
        t = np.maximum(s.pay[k:] - settle, 0) / 365.0
        dc = bond.effective_day_count
        freq = bond.freq if bond.freq else None
        ref = (date.fromordinal(int(s.ref_start[k])), date.fromordinal(int(s.ref_end[k])))
        a_start, a_end = int(s.accr_start[k]), int(s.accr_end[k])
        settle_d = date.fromordinal(settle)
        if bond.ex_coupon_days and bond.freq and (a_end - settle) <= bond.ex_coupon_days:
            # Ex-coupon: the buyer does not receive the next coupon; accrued is negative.
            cf = cf.copy()
            cf[0] -= s.coupon_amt[k]
            accrued = -bond.face * bond.coupon * year_fraction(settle_d, date.fromordinal(a_end), dc, *ref, freq)
        elif settle == a_start or bond.freq == 0:
            # Zero / cumulative (single-payment) bonds trade on a dirty-price basis:
            # accrual over the whole life would otherwise drive clean prices negative.
            accrued = 0.0
        else:
            accrued = bond.face * bond.coupon * year_fraction(date.fromordinal(a_start), settle_d, dc, *ref, freq)
        return cf, t, accrued

    def batch(self, bond_idx: np.ndarray, settle_ord: np.ndarray) -> CashflowBatch:
        bond_idx = np.asarray(bond_idx, dtype=np.int64)
        settle_ord = np.asarray(settle_ord, dtype=np.int64)
        n = len(bond_idx)
        rows = [self._row(int(i), int(s)) for i, s in zip(bond_idx, settle_ord)]
        m = max((len(r[0]) for r in rows if r is not None), default=1)
        cf = np.zeros((n, m))
        t = np.zeros((n, m))
        accrued = np.full(n, np.nan)
        valid = np.zeros(n, dtype=bool)
        for j, r in enumerate(rows):
            if r is None:
                continue
            c, tt, a = r
            cf[j, : len(c)] = c
            t[j, : len(tt)] = tt
            accrued[j] = a
            valid[j] = True
        return CashflowBatch(cf, t, accrued, valid)
