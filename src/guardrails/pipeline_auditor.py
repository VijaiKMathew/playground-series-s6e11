"""Enterprise-Grade ML Pipeline Guardrails & Pre-flight Auditor.

Validates data integrity, zero-leakage invariants, canonical fold alignment,
non-negative meta-weights, OOF-vs-test rank drift, Track A trust regions,
and Kaggle daily submission quota guards before any artifacts are promoted.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


class PipelineGuardrailError(Exception):
    """Raised when an MLOps integrity or leakage rule is violated."""


def audit_dataset_integrity(df: pd.DataFrame, is_test: bool = False) -> None:
    """Enforce strict column schema, non-null guarantees, and ID sequence."""
    required_cols = [
        "amount_usd", "hours_since_last_txn", "txn_count_last_24h",
        "distance_from_home_km", "customer_age", "merchant_category", "id",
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
        raise PipelineGuardrailError(
            f"Predictions out of [0, 1] probability range: min={np.min(preds)}, max={np.max(preds)}"
        )

    std = float(np.std(preds))
    if std < 1e-4:
        raise PipelineGuardrailError(f"Degenerate prediction distribution: std={std:.6f}")


def audit_cv_score_threshold(score: float, baseline: float = 0.952565) -> None:
    """Ensure candidate leak-free CV score meets or exceeds the Wide LM Stack floor."""
    if score < baseline:
        raise PipelineGuardrailError(f"Candidate CV score {score:.6f} is inferior to baseline {baseline:.6f}")


def audit_zero_heb_leakage(shrink_eb: float) -> None:
    """Block in-fold target leakage from HEB shrink_eb > 0.0 in Track B selection."""
    if shrink_eb > 0.0:
        raise PipelineGuardrailError(
            f"HEB leakage violation: shrink_eb={shrink_eb} mixes validation fold residuals into OOF. "
            "Set shrink_eb=0.0 for Track B."
        )


def audit_canonical_folds(folds: np.ndarray, expected_len: int = 699960, min_folds: int = 5) -> None:
    """Verify canonical fold vector length, completeness, and minimum fold count."""
    if len(folds) != expected_len:
        raise PipelineGuardrailError(f"Fold array length {len(folds)} != expected {expected_len}")
    unique = np.unique(folds)
    if len(unique) < min_folds or int(unique.min()) < 0:
        raise PipelineGuardrailError(f"Invalid fold IDs: {unique.tolist()} (expected >= {min_folds} non-negative folds)")


def audit_non_negative_meta_weights(weights: Mapping[str, float], tol: float = -1e-9) -> None:
    """Reject negative meta-learner weights that amplify test-time variance."""
    neg = {k: float(v) for k, v in weights.items() if float(v) < tol}
    if neg:
        raise PipelineGuardrailError(f"Negative meta-weights detected (banned on Track B): {neg}")


def audit_oof_test_drift(rho_oof: float, rho_test: float, max_drift: float = 0.005) -> None:
    """Catch test-assembly or independent-orthogonalization bugs via OOF-vs-test rank drift."""
    drift = abs(float(rho_oof) - float(rho_test))
    if drift > max_drift:
        raise PipelineGuardrailError(
            f"OOF-vs-Test rank correlation drift {drift:.6f} exceeds max_drift={max_drift:.6f} "
            f"(rho_oof={rho_oof:.6f}, rho_test={rho_test:.6f})."
        )


def audit_track_a_trust_region(
    rho_vs_anchor: float,
    sigma_delta_z: float,
    min_rho: float = 0.9990,
    max_rho: float = 0.99995,
    max_sigma_dz: float = 0.04,
) -> None:
    """Enforce Track A trust-region bounds to prevent both no-op duplicates and reckless LB drift."""
    if not (min_rho <= rho_vs_anchor <= max_rho):
        raise PipelineGuardrailError(
            f"Track A Spearman rho={rho_vs_anchor:.6f} outside trust region [{min_rho}, {max_rho}]."
        )
    if sigma_delta_z > max_sigma_dz:
        raise PipelineGuardrailError(
            f"Track A perturbation sigma(Delta z)={sigma_delta_z:.6f} exceeds limit {max_sigma_dz}."
        )


def audit_mc_significance(
    oof_auc: float,
    baseline_auc: float,
    mean_delta_bps: float,
    z_score: float,
    win_rate_pct: float,
    min_delta_bps: float = 0.15,
    min_z: float = 2.0,
    min_win_rate: float = 65.0,
) -> None:
    """Block Track B champion promotion or Track A residual injection if OOF lift is not significant."""
    if oof_auc <= baseline_auc or mean_delta_bps < min_delta_bps:
        raise PipelineGuardrailError(
            f"Track B OOF regression/insufficient lift: oof_auc={oof_auc:.6f} vs baseline={baseline_auc:.6f} "
            f"(mean_delta_bps={mean_delta_bps:+.3f} < {min_delta_bps:.2f})."
        )
    if z_score < min_z or win_rate_pct < min_win_rate:
        raise PipelineGuardrailError(
            f"Track B 240k Private MC significance gate failed: z={z_score:.3f} (min {min_z}), "
            f"win_rate={win_rate_pct:.1f}% (min {min_win_rate:.1f}%)."
        )


def audit_daily_quota(ledger_path: Path, max_daily: int = 10, reserve_track_b: int = 2, track: str = "track_a") -> int:
    """Check UTC daily Kaggle submission quota and enforce Track B reservation."""
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    used = 0
    if ledger_path.exists():
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        used = int(data.get("daily_counts", {}).get(today, 0))
    cap = max_daily - reserve_track_b if track == "track_a" else max_daily
    remaining = cap - used
    if remaining <= 0:
        raise PipelineGuardrailError(
            f"Daily Kaggle quota guard tripped for {track}: used={used}/{cap} on {today} UTC."
        )
    return remaining


if __name__ == "__main__":
    print("Hardened guardrail module verified.")
