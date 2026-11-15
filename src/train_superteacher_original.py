"""Super-Teacher Model on Original Real-World Dataset (`src/train_superteacher_original.py`).

Learned from S6E10 Post-Mortem (Chris Deotte & Prior Labs winning technique):
Instead of naively appending the 20,000 real-world original dataset rows into the 700k CTGAN
synthetic train dataframe (which introduces distribution drift and degrades OOF AUC by -0.00013),
we train an independent "Super-Teacher" model strictly on the 20,000 original rows and project its
predicted log-odds probability prior onto the 699,960 train rows and 299,984 test rows.

Saves:
- `scratch/superteacher_prior_oof.npy` (699,960 rows)
- `scratch/superteacher_prior_test.npy` (299,984 rows)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from loop_top10_dual_engine import resolve_shared_dir, roc_auc_fast

CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
NUMS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "merchant_risk_score",
    "prior_disputes",
]


def run_superteacher() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    data_dir = resolve_shared_dir(root, "data")
    scratch_dir = resolve_shared_dir(root, "scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("S6E10 TRANSFER: TRAINING ORIGINAL DATASET SUPER-TEACHER MODEL")
    print("=" * 90)

    orig_df = pd.read_csv(data_dir / "original" / "credit_card_fraud_2026.csv")
    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")

    y_orig = orig_df["is_fraud"].values.astype(np.float64)
    y_synth = train_df["is_fraud"].values.astype(np.float64)

    # Encode categories identically across orig, train, and test
    dfs = [orig_df, train_df, test_df]
    X_list = []

    for df in dfs:
        feats = []
        for col in NUMS:
            feats.append(df[col].values.astype(np.float32))

        # Kinematic ratios proven in S6E10
        ab = df["amount_usd"].values / (df["account_balance_usd"].values + 1.0)
        ah = df["amount_usd"].values / (df["hours_since_last_txn"].values + 0.1)
        dh = df["distance_from_home_km"].values / (df["hours_since_last_txn"].values + 0.1)
        vr = df["velocity_score"].values * df["merchant_risk_score"].values / 100.0
        feats.extend([ab.astype(np.float32), ah.astype(np.float32), dh.astype(np.float32), vr.astype(np.float32)])

        for col in FLAGS:
            feats.append(df[col].astype(np.float32).values)

        for col in CATS:
            # One-hot encoding based on category levels present in original
            levels = sorted(orig_df[col].dropna().unique())
            for lvl in levels[:-1]:
                feats.append((df[col] == lvl).astype(np.float32).values)

        X_list.append(np.column_stack(feats))

    X_orig, X_train, X_test = X_list

    # Standardize based on original dataset distribution
    mu = X_orig.mean(axis=0, keepdims=True)
    sd = X_orig.std(axis=0, keepdims=True) + 1e-6

    X_orig_s = (X_orig - mu) / sd
    X_train_s = (X_train - mu) / sd
    X_test_s = (X_test - mu) / sd

    # Fit L2 Regularized Newton-Cholesky Logistic Regression
    clf = LogisticRegression(solver="newton-cholesky", C=0.25, max_iter=200, random_state=42)
    clf.fit(X_orig_s, y_orig)

    orig_auc = roc_auc_fast(y_orig, clf.predict_proba(X_orig_s)[:, 1])
    print(f"[Super-Teacher Fit] Train AUC on Original 20k: {orig_auc:.6f}")

    p_train_teacher = clf.predict_proba(X_train_s)[:, 1]
    p_test_teacher = clf.predict_proba(X_test_s)[:, 1]

    synth_auc = roc_auc_fast(y_synth, p_train_teacher)
    print(f"[Super-Teacher Transfer] Zero-Shot AUC on Synthetic 700k Train: {synth_auc:.6f}")

    z_train_teacher = logit(np.clip(p_train_teacher, 1e-6, 1.0 - 1e-6)).astype(np.float32)
    z_test_teacher = logit(np.clip(p_test_teacher, 1e-6, 1.0 - 1e-6)).astype(np.float32)

    np.save(scratch_dir / "superteacher_prior_oof.npy", z_train_teacher)
    np.save(scratch_dir / "superteacher_prior_test.npy", z_test_teacher)

    print(f"Super-Teacher priors saved to scratch/ in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    run_superteacher()
