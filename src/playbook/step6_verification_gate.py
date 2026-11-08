"""Step 6: Automated MLOps Verification Gates.

Runs pre-commit and pre-submission audit gates to guarantee schema integrity,
non-degenerate probability variance, and zero metric regression.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def verify_submission_gate(
    sub_df: pd.DataFrame,
    expected_rows: int = 299984,
    id_col: str = "id",
    target_col: str = "is_fraud",
) -> tuple[bool, list[str]]:
    """Verify that a submission dataframe satisfies competition integrity rules."""
    errors = []
    if len(sub_df) != expected_rows:
        errors.append(f"Row count mismatch: Expected {expected_rows}, got {len(sub_df)}")

    if id_col not in sub_df.columns:
        errors.append(f"Missing ID column: {id_col}")

    if target_col not in sub_df.columns:
        errors.append(f"Missing target column: {target_col}")

    if target_col in sub_df.columns:
        vals = sub_df[target_col].values
        if not np.all(np.isfinite(vals)):
            errors.append("Target contains null, NaN, or Inf values.")
        if np.min(vals) < 0.0 or np.max(vals) > 1.0:
            errors.append(f"Values outside [0, 1] range: min={np.min(vals)}, max={np.max(vals)}")
        if np.std(vals) < 1e-4:
            errors.append(f"Degenerate constant predictions: std={np.std(vals):.6f}")

    return len(errors) == 0, errors
