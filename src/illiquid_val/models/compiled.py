"""Flat-array compilation of fitted HistGradientBoosting quantile models.

scikit-learn predicts tree by tree from Python (one call per tree), so with
3 models x 250 trees a *single* bond pays ~750 calls of fixed overhead
(~20 ms). Here every node of every tree is packed into contiguous arrays and
all trees advance one depth level per vectorised step:

    node <- where(isnan(x[f]), missing_left ? left : right, x[f] <= thr ? left : right)

Cost is O(max_depth) numpy operations, independent of the number of trees.
Traversal mirrors ``_predictor.pyx::_predict_one_from_raw_data`` for numeric
splits exactly; outputs match sklearn up to floating-point summation order
(|diff| < 1e-9 bps, asserted in the tests).
"""

from __future__ import annotations

import numpy as np


class CompiledForest:
    def __init__(self, models: list):
        feats, thr, left, right, miss, leaf, value, roots, group = [], [], [], [], [], [], [], [], []
        self.baselines = np.array([float(np.ravel(m._baseline_prediction)[0]) for m in models])
        offset = 0
        for g, m in enumerate(models):
            for it in m._predictors:
                for pred in it:
                    nd = pred.nodes
                    if nd["is_categorical"].any():
                        raise ValueError("categorical splits are not supported by CompiledForest")
                    feats.append(nd["feature_idx"].astype(np.int64))
                    thr.append(nd["num_threshold"].astype(np.float64))
                    left.append(nd["left"].astype(np.int64) + offset)
                    right.append(nd["right"].astype(np.int64) + offset)
                    miss.append(nd["missing_go_to_left"].astype(bool))
                    leaf.append(nd["is_leaf"].astype(bool))
                    value.append(nd["value"].astype(np.float64))
                    roots.append(offset)
                    group.append(g)
                    offset += len(nd)
        self.feature = np.concatenate(feats)
        self.threshold = np.concatenate(thr)
        self.left = np.concatenate(left)
        self.right = np.concatenate(right)
        self.missing_left = np.concatenate(miss)
        self.is_leaf = np.concatenate(leaf)
        self.value = np.concatenate(value)
        self.roots = np.array(roots, dtype=np.int64)
        self.group = np.array(group, dtype=np.int64)
        self.n_groups = len(models)
        # leaves point to themselves so the loop can run a fixed number of steps
        self.left[self.is_leaf] = np.nonzero(self.is_leaf)[0]
        self.right[self.is_leaf] = np.nonzero(self.is_leaf)[0]
        self.feature[self.is_leaf] = 0

    def predict(self, X: np.ndarray) -> np.ndarray:
        """(N, n_models) raw predictions, equal to each model's ``predict`` up to summation order."""
        X = np.ascontiguousarray(X, dtype=np.float64)
        n = X.shape[0]
        node = np.broadcast_to(self.roots, (n, len(self.roots))).copy()
        rows = np.arange(n)[:, None]
        while True:
            active = ~self.is_leaf[node]
            if not active.any():
                break
            x = X[rows, self.feature[node]]
            go_left = np.where(np.isnan(x), self.missing_left[node], x <= self.threshold[node])
            node = np.where(go_left, self.left[node], self.right[node])
        leaf_vals = self.value[node]  # (N, n_trees)
        out = np.zeros((n, self.n_groups))
        for g in range(self.n_groups):
            out[:, g] = leaf_vals[:, self.group == g].sum(axis=1) + self.baselines[g]
        return out
