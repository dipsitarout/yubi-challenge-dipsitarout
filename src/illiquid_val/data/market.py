"""In-memory market snapshot shared by every pipeline stage."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from ..instruments.bond import Bond
from ..pricing.cashflows import CashflowEngine
from ..pricing.valuation import PricingContext


@dataclass
class MarketData:
    bonds: list[Bond]
    dates: list[date]  # sorted business dates; index = day_idx
    curve_params: np.ndarray  # (D, 6) fitted NSS params per date
    trades: pd.DataFrame  # trade_id, day_idx, bond_idx, clean_price, size_cr
    truth_trades: pd.DataFrame | None = None  # trade_id, true_clean_price
    truth_snapshot: pd.DataFrame | None = None  # bond_id, true_clean_price (as of last date)
    quality: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.engine = CashflowEngine(self.bonds)
        self.bond_index = {b.bond_id: i for i, b in enumerate(self.bonds)}
        self.date_ord = np.array([d.toordinal() for d in self.dates], dtype=np.int64)

    def context(self, bond_idx, day_idx) -> PricingContext:
        day_idx = np.asarray(day_idx, dtype=np.int64)
        return PricingContext.build(self.engine, self.curve_params, bond_idx, self.date_ord[day_idx], day_idx)
