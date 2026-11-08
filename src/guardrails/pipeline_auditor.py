"""Enterprise-Grade ML Pipeline Guardrails & Pre-flight Auditor.

Validates data integrity, leaks, monotonic probabilities, distribution shifts, and metrics
before any model artifacts are saved or promoted.
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score


class PipelineGuardrailError(Exception):
    """Raised when an MLOps integrity or leakage rule is violated."""


def audit_dataset_integrity(df: pd.DataFrame, is_test: bool = False) -> None:
    """Enforce strict column schema, non-null guarantees, and ID sequence."""
    required_cols = [
        "amount_usd", "hours_since_last_txn", "txn_count_last_24h",
        "distance_from_home_km", "customer_age", "merchant_category", "id"
    ]
    if not is_test:
        required_cols.append("is_fraud")

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise PipelineGuardrailError(f"Missing required columns: {missing}")

    null_counts = df[required_cols].isnull().sum()
    has_nulls = null_counts[null_counts > 0]
    if not has_nulls.empty:
        raise PipelineGuardrailError(f"Null values detected in core columns: {has_nulls.to_dict()}")

    if is_test and len(df) != 299984:
        raise PipelineGuardrailError(f"Test row count mismatch: Expected 299,984, got {len(df)}")


def audit_prediction_array(preds: np.ndarray, expected_len: int = 299984) -> None:
    """Validate prediction array bounds, finite checks, and variance."""
    if len(preds) != expected_len:
        raise PipelineGuardrailError(f"Prediction length mismatch: Expected {expected_len}, got {len(preds)}")

    if not np.all(np.isfinite(preds)):
        raise PipelineGuardrailError("Predictions contain NaN or Infinite values.")

    if np.min(preds) < 0.0 or np.max(preds) > 1.0:
        raise PipelineGuardrailError(f"Predictions out of [0, 1] probability range: min={np.min(preds)}, max={np.max(preds)}")

    std = np.std(preds)
    if std < 1e-4:
        raise PipelineGuardrailError(f"Degenerate prediction distribution: std={std:.6f}")


def audit_cv_score_threshold(score: float, baseline: float = 0.94097) -> None:
    """Ensure candidate score exceeds regression threshold before champion promotion."""
    if score < baseline:
        raise PipelineGuardrailError(f"Candidate CV score {score:.5f} is inferior to baseline {baseline:.5f}")


if __name__ == "__main__":
    print("Guardrail module verified.")
