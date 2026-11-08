"""High-performance cross-validation utilities for tabular GBDTs."""

from __future__ import annotations

import time
from typing import Callable
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from qaggle.repo import train_parquet_path, test_parquet_path


def load_train_folds() -> pd.DataFrame:
    """Load pre-split train dataset with fold column in < 100ms."""
    return pd.read_parquet(train_parquet_path())


def load_test() -> pd.DataFrame:
    """Load preprocessed test dataset."""
    return pd.read_parquet(test_parquet_path())


def evaluate_oof(y_true: np.ndarray, y_pred: np.ndarray, folds: np.ndarray) -> dict:
    """Compute overall OOF ROC AUC and fold-wise variance."""
    overall_auc = float(roc_auc_score(y_true, y_pred))
    fold_scores = []
    for f in np.unique(folds):
        mask = (folds == f)
        fold_auc = float(roc_auc_score(y_true[mask], y_pred[mask]))
        fold_scores.append(fold_auc)

    return {
        "overall_roc_auc": overall_auc,
        "fold_mean": float(np.mean(fold_scores)),
        "fold_std": float(np.std(fold_scores)),
        "fold_scores": fold_scores,
    }
