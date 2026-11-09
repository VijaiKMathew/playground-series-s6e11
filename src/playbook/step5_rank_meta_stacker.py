"""Step 5: Constrained Rank Normalization and Power Averaging Meta-Stacker.

Implements percentile rank transformation and generalized p-norm power averaging
with SLSQP weight optimization directly maximizing ROC-AUC.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def percentile_rank_transform(matrix: np.ndarray) -> np.ndarray:
    """Normalize input predictions to uniform percentile ranks [0, 1]."""
    if matrix.ndim == 1:
        return (rankdata(matrix) - 0.5) / len(matrix)
    ranks = np.zeros_like(matrix, dtype=np.float64)
    for j in range(matrix.shape[1]):
        ranks[:, j] = (rankdata(matrix[:, j]) - 0.5) / matrix.shape[0]
    return ranks


def compute_power_average(ranks: np.ndarray, weights: np.ndarray, p: float = 1.0) -> np.ndarray:
    """Compute generalized p-norm weighted average over percentile ranks."""
    w = np.array(weights, dtype=np.float64) / np.sum(weights)
    if p == 1.0:
        return np.dot(ranks, w)
    powered = np.power(np.clip(ranks, 1e-12, 1.0), p)
    weighted_sum = np.dot(powered, w)
    return np.power(weighted_sum, 1.0 / p)


class RankPowerMetaStacker:
    """Meta-stacking engine optimizing power averages across multi-paradigm predictions."""

    def __init__(self, power_grid: list[float] | None = None):
        self.power_grid = power_grid or [0.8, 1.0, 1.2, 1.5, 2.0]
        self.best_weights: np.ndarray | None = None
        self.best_power: float = 1.0
        self.best_auc: float = -1.0

    def fit(self, oof_matrix: np.ndarray, y_true: np.ndarray) -> RankPowerMetaStacker:
        _n_samples, n_models = oof_matrix.shape
        ranks = percentile_rank_transform(oof_matrix)

        best_auc = roc_auc_score(y_true, np.mean(ranks, axis=1))
        best_weights = np.ones(n_models) / n_models
        best_power = 1.0

        for p in self.power_grid:
            def objective(w: np.ndarray, cur_p: float = p) -> float:
                non_neg = np.maximum(0, w)
                if np.sum(non_neg) == 0:
                    return 0.0
                blend = compute_power_average(ranks, non_neg, p=cur_p)
                return -roc_auc_score(y_true, blend)

            init_w = np.ones(n_models) / n_models
            bounds = [(0.0, 1.0) for _ in range(n_models)]
            res = minimize(
                objective,
                init_w,
                method="SLSQP",
                bounds=bounds,
                constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                options={"maxiter": 200, "ftol": 1e-7},
            )
            score = -res.fun
            if score > best_auc:
                best_auc = score
                best_power = p
                best_weights = res.x / np.sum(res.x)

        self.best_weights = best_weights
        self.best_power = best_power
        self.best_auc = best_auc
        return self

    def transform(self, test_matrix: np.ndarray) -> np.ndarray:
        if self.best_weights is None:
            raise ValueError("Stacker has not been fitted.")
        ranks = percentile_rank_transform(test_matrix)
        blend = compute_power_average(ranks, self.best_weights, p=self.best_power)
        return percentile_rank_transform(blend)
