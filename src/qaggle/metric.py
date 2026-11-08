"""ROC AUC metric computation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_roc_auc(y_true: np.ndarray | list, y_pred: np.ndarray | list) -> float:
    """Compute Area Under the Receiver Operating Characteristic Curve."""
    return float(roc_auc_score(y_true, y_pred))


def selftest() -> bool:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0.1, 0.4, 0.35, 0.8])
    score = compute_roc_auc(y_true, y_pred)
    assert 0.0 <= score <= 1.0, f"Unexpected score: {score}"
    return True


if __name__ == "__main__":
    if selftest():
        print("metric self-test passed")
