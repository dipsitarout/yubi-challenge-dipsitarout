"""Gradient-boosted quantile regression on the anchor residual.

Target: ``spread_bps - anchor``. Predicting the residual rather than the spread
level keeps the target stationary across regimes; histogram GBMs cannot
extrapolate beyond the training range, so a level target would systematically
under-predict during a stress widening never seen in training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..features.builder import FEATURES
from .compiled import CompiledForest


class QuantileGBM:
    def __init__(self, quantiles=(0.05, 0.5, 0.95), max_iter: int = 250, learning_rate: float = 0.05,
                 max_leaf_nodes: int = 31, min_samples_leaf: int = 40, l2: float = 1.0, random_state: int = 0):
        self.quantiles = tuple(sorted(quantiles))
        self.params = dict(max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
                           min_samples_leaf=min_samples_leaf, l2_regularization=l2, random_state=random_state,
                           early_stopping=False)
        self.features = list(FEATURES)
        self.models: dict[float, HistGradientBoostingRegressor] = {}

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.features].to_numpy(dtype=np.float64)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "QuantileGBM":
        # sector_code is fed as an ordinal-coded numeric: trees split it freely, and numeric-only
        # splits let the fitted ensemble be compiled into flat arrays (see models.compiled).
        X = self._X(df)
        for q in self.quantiles:
            m = HistGradientBoostingRegressor(loss="quantile", quantile=q, **self.params)
            self.models[q] = m.fit(X, y)
        self.compiled = CompiledForest([self.models[q] for q in self.quantiles])
        return self

    def predict_sklearn(self, df: pd.DataFrame) -> np.ndarray:
        X = self._X(df)
        return np.column_stack([self.models[q].predict(X) for q in self.quantiles])

    # Below this many rows the compiled flat-array path wins (latency: no per-tree Python calls);
    # above it sklearn's multithreaded Cython predictor wins (throughput). Outputs agree to ~1e-13.
    COMPILED_MAX_ROWS = 64

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """(N, len(quantiles)) residual quantiles, sorted along axis 1 (no crossing)."""
        if len(df) == 0:
            return np.zeros((0, len(self.quantiles)))
        raw = self.compiled.predict(self._X(df)) if len(df) <= self.COMPILED_MAX_ROWS else self.predict_sklearn(df)
        return np.sort(raw, axis=1)
