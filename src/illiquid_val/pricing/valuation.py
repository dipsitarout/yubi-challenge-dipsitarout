"""High-level helpers combining cash flows, the daily risk-free curve and the solvers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..curves.nss import nss_zero
from .cashflows import CashflowBatch, CashflowEngine
from .pricer import dirty_from_spread, spread_dv01, spread_from_dirty, yield_from_dirty


@dataclass
class PricingContext:
    """Cash flows + discount curve for a set of (bond, settlement-date) queries."""

    batch: CashflowBatch
    z: np.ndarray  # (N, M) zero rates at each cash-flow time
    freq: np.ndarray

    @classmethod
    def build(cls, engine: CashflowEngine, curve_params: np.ndarray, bond_idx, settle_ord, day_idx) -> "PricingContext":
        bond_idx = np.asarray(bond_idx, dtype=np.int64)
        batch = engine.batch(bond_idx, np.asarray(settle_ord))
        z = nss_zero(curve_params[np.asarray(day_idx, dtype=np.int64)], batch.t)
        freq = np.array([engine.bonds[i].freq for i in bond_idx], dtype=np.int64)
        return cls(batch, z, freq)

    @property
    def valid(self) -> np.ndarray:
        return self.batch.valid

    def clean_from_spread(self, s: np.ndarray) -> np.ndarray:
        s = np.where(self.valid, s, 0.0)
        out = dirty_from_spread(self.batch.cf, self.batch.t, self.z, s) - np.nan_to_num(self.batch.accrued)
        return np.where(self.valid, out, np.nan)

    def spread_from_clean(self, clean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dirty = np.asarray(clean, dtype=np.float64) + np.nan_to_num(self.batch.accrued)
        s, ok = spread_from_dirty(self.batch.cf, self.batch.t, self.z, np.where(self.valid, dirty, np.nan))
        ok &= self.valid
        return np.where(ok, s, np.nan), ok

    def ytm_from_clean(self, clean: np.ndarray) -> np.ndarray:
        dirty = np.asarray(clean, dtype=np.float64) + np.nan_to_num(self.batch.accrued)
        y, ok = yield_from_dirty(self.batch.cf, self.batch.t, np.where(self.valid, dirty, np.nan), self.freq)
        return np.where(ok & self.valid, y, np.nan)

    def dv01(self, s: np.ndarray) -> np.ndarray:
        return spread_dv01(self.batch.cf, self.batch.t, self.z, np.nan_to_num(s))
