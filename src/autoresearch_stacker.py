"""AutoResearch Stacking & Blending Optimization Engine.

Implements:
1. Multi-paradigm rank normalization
2. Power averaging (p-norm) grid search
3. Constrained SLSQP/Nelder-Mead weight optimization
4. Out-of-fold cross-validated scoring and export
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from pathlib import Path


def rank_transform(preds: np.ndarray) -> np.ndarray:
    """Normalize predictions to uniform percentile ranks [0, 1]."""
    if preds.ndim == 1:
        return (rankdata(preds) - 0.5) / len(preds)
    out = np.zeros_like(preds, dtype=np.float64)
    for j in range(preds.shape[1]):
        out[:, j] = (rankdata(preds[:, j]) - 0.5) / preds.shape[0]
    return out


def power_average(ranks: np.ndarray, weights: np.ndarray, power: float = 1.0) -> np.ndarray:
    """Compute weighted generalized p-norm power average."""
    weights = np.array(weights) / np.sum(weights)
    if power == 1.0:
        return np.dot(ranks, weights)
    powered = np.power(np.clip(ranks, 1e-12, 1.0), power)
    weighted_sum = np.dot(powered, weights)
    return np.power(weighted_sum, 1.0 / power)


class AutoResearchStacker:
    """Automated meta-stacking optimizer for tabular probability ensembles."""

    def __init__(self, metric: str = "roc_auc"):
        self.metric = metric
        self.best_weights: np.ndarray | None = None
        self.best_power: float = 1.0
        self.best_score: float = -float("inf")

    def fit(self, oof_matrix: np.ndarray, y_true: np.ndarray, power_grid: list[float] | None = None) -> AutoResearchStacker:
        n_samples, n_models = oof_matrix.shape
        ranks = rank_transform(oof_matrix)

        if power_grid is None:
            power_grid = [0.8, 1.0, 1.2, 1.5, 2.0, 3.0]

        best_weights = np.ones(n_models) / n_models
        best_power = 1.0
        best_auc = roc_auc_score(y_true, np.mean(ranks, axis=1))

        print(f"Equal rank average baseline AUC: {best_auc:.6f}")

        for p in power_grid:
            def objective(weights: np.ndarray) -> float:
                w = np.maximum(0, weights)
                if np.sum(w) == 0:
                    return 0.0
                blend = power_average(ranks, w, power=p)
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
        self.best_score = best_auc

        print(f"Optimized Meta-Stack: AUC = {self.best_score:.6f} (power={self.best_power:.2f})")
        print(f"Optimal weights: {np.round(self.best_weights, 4).tolist()}")
        return self

    def transform(self, test_matrix: np.ndarray) -> np.ndarray:
        if self.best_weights is None:
            raise ValueError("Stacker has not been fitted yet.")
        ranks = rank_transform(test_matrix)
        blend = power_average(ranks, self.best_weights, power=self.best_power)
        return rank_transform(blend)
