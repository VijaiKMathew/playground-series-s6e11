#!/usr/bin/env python3
"""Unified v59/v60 Leak-Free Feature Backbone (`src/features_v59.py`).

Fixes F-07 (`src/features.py` & `cKDTree` original-20k manifold features unwired from trainers):
1. Wires all curated forensics & kinematic features from `src/features.py`.
2. Adds GReaT/CTGAN decimal & sub-cent digit keys (`d1`, `d2`, `mod100`, exact frequency counts)
   plus 14 high-signal 2-way digit crosses.
3. Computes strictly fold-isolated out-of-fold m-estimate Target Encoding (`shrink_eb=0.0`).
4. Computes `cKDTree` Original-20k Manifold Distance & Real Fraud Prior features strictly against
   `data/original/credit_card_fraud_2026.csv` (zero row concatenation drift).
5. Provides verified 4-zone synthetic zero-fraud manifold masks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import CATEGORICAL_COLS, engineer_features

DECIMAL_COLS = [
    "merchant_risk_score",
    "velocity_score",
    "hours_since_last_txn",
    "amount_usd",
    "distance_from_home_km",
    "account_balance_usd",
]

CKDTREE_CONTINUOUS_COLS = [
    "amount_usd",
    "account_balance_usd",
    "merchant_risk_score",
    "velocity_score",
    "hours_since_last_txn",
    "distance_from_home_km",
    "customer_age",
    "card_age_months",
]


def compute_zero_fraud_zone_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute verified synthetic generator zero-fraud zone masks (Zones 1-4)."""
    clean_cols = [
        "cvv_retry_count",
        "prior_disputes",
        "is_new_merchant",
        "is_foreign_transaction",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt",
    ]
    clean = pd.Series(True, index=df.index)
    for col in clean_cols:
        clean &= (~df[col]) if df[col].dtype == bool else (df[col] == 0)

    z1 = (df["merchant_risk_score"] < 13.1).to_numpy()
    z2 = ((df["velocity_score"] <= 4.1) & (df["merchant_risk_score"] <= 20.0)).to_numpy()
    z3 = (clean & (df["velocity_score"] <= 4.1) & (df["merchant_risk_score"] <= 33.8)).to_numpy()
    z4 = (clean & (df["velocity_score"] <= 6.0) & (df["merchant_risk_score"] <= 25.0)).to_numpy()
    return {"z1": z1, "z2": z2, "z3": z3, "z4": z4, "zall_1_4": z1 | z2 | z3 | z4}


def add_ckdtree_original_manifold_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    orig_df: pd.DataFrame,
    ks: tuple[int, ...] = (5, 20, 50),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Query k-nearest neighbors in the 20k original real-world dataset without row concatenation."""
    X_orig_raw = np.column_stack(
        [np.log1p(np.maximum(0.0, orig_df[c].to_numpy(dtype=np.float64))) for c in CKDTREE_CONTINUOUS_COLS]
    )
    mu = X_orig_raw.mean(axis=0, keepdims=True)
    sd = X_orig_raw.std(axis=0, keepdims=True) + 1e-6
    X_orig = (X_orig_raw - mu) / sd
    y_orig = orig_df["is_fraud"].to_numpy(dtype=np.float64)

    tree = cKDTree(X_orig)
    max_k = max(ks)

    def _query(df: pd.DataFrame) -> pd.DataFrame:
        X_raw = np.column_stack(
            [np.log1p(np.maximum(0.0, df[c].to_numpy(dtype=np.float64))) for c in CKDTREE_CONTINUOUS_COLS]
        )
        X_norm = (X_raw - mu) / sd
        dists, idxs = tree.query(X_norm, k=max_k, workers=-1)
        out = {}
        for k in ks:
            dk = dists[:, :k]
            ik = idxs[:, :k]
            out[f"orig_ckd_dist_mean_k{k}"] = dk.mean(axis=1).astype(np.float32)
            out[f"orig_ckd_dist_max_k{k}"] = dk[:, -1].astype(np.float32)
            # Inverse-distance weighted original fraud prior
            w = 1.0 / (dk + 1e-3)
            out[f"orig_ckd_fraud_prior_k{k}"] = (
                (w * y_orig[ik]).sum(axis=1) / w.sum(axis=1)
            ).astype(np.float32)
        out["orig_ckd_dist_ratio_k5_k50"] = (
            out["orig_ckd_dist_mean_k5"] / (out["orig_ckd_dist_mean_k50"] + 1e-4)
        ).astype(np.float32)
        return pd.DataFrame(out, index=df.index)

    return _query(train_df), _query(test_df)


def add_decimal_digit_and_infold_te_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    m_smooth: float = 25.0,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build GReaT/CTGAN decimal digit keys, crosses, and strictly fold-isolated OOF m-estimate TE."""
    n_tr = len(train_df)
    full = pd.concat([train_df, test_df], ignore_index=True)

    digit_feats: dict[str, np.ndarray] = {}
    cat_cross_names: list[str] = []

    for col in DECIMAL_COLS:
        vals = full[col].to_numpy(dtype=np.float64)
        d1 = (np.floor(np.abs(vals) * 10.0 + 1e-6).astype(np.int64)) % 10
        d2 = (np.rint(np.abs(vals) * 100.0).astype(np.int64)) % 100
        digit_feats[f"v59_d1_{col}"] = d1.astype(np.int32)
        digit_feats[f"v59_d2_{col}"] = d2.astype(np.int32)
        digit_feats[f"v59_d2_{col}_is0"] = (d2 == 0).astype(np.float32)
        digit_feats[f"v59_d2_{col}_is99"] = (d2 == 99).astype(np.float32)
        cat_cross_names.append(f"v59_d1_{col}")

        # Exact collision count strictly computed on train only (zero test frequency leakage)
        tr_vals = train_df[col].to_numpy(dtype=np.float64)
        tr_counts = pd.Series(tr_vals).value_counts()
        digit_feats[f"v59_tr_freq_{col}"] = np.log1p(
            pd.Series(vals).map(tr_counts).fillna(0.0).to_numpy(dtype=np.float32)
        )

    cat_code = pd.factorize(full["merchant_category"].astype(str))[0].astype(np.int64)
    chn_code = pd.factorize(full["channel"].astype(str))[0].astype(np.int64)
    tod_code = full["time_of_day_hour"].to_numpy(dtype=np.int64)
    flg_code = full["flag_state"].to_numpy(dtype=np.int64)

    d1_mrk = digit_feats["v59_d1_merchant_risk_score"].astype(np.int64)
    d1_vel = digit_feats["v59_d1_velocity_score"].astype(np.int64)
    d1_hrs = digit_feats["v59_d1_hours_since_last_txn"].astype(np.int64)
    d1_amt = digit_feats["v59_d1_amount_usd"].astype(np.int64)
    d1_dst = digit_feats["v59_d1_distance_from_home_km"].astype(np.int64)
    d1_bal = digit_feats["v59_d1_account_balance_usd"].astype(np.int64)

    cross_specs = [
        ("v59_x_mrk_vel", d1_mrk * 10 + d1_vel),
        ("v59_x_hrs_vel", d1_hrs * 10 + d1_vel),
        ("v59_x_mrk_hrs", d1_mrk * 10 + d1_hrs),
        ("v59_x_amt_vel", d1_amt * 10 + d1_vel),
        ("v59_x_dst_mrk", d1_dst * 10 + d1_mrk),
        ("v59_x_bal_mrk", d1_bal * 10 + d1_mrk),
        ("v59_x_bal_vel", d1_bal * 10 + d1_vel),
        ("v59_x_amt_hrs", d1_amt * 10 + d1_hrs),
        ("v59_x_mrk_cat", d1_mrk * 32 + cat_code),
        ("v59_x_vel_chn", d1_vel * 16 + chn_code),
        ("v59_x_hrs_tod", d1_hrs * 32 + tod_code),
        ("v59_x_mrk_flg", d1_mrk * 64 + flg_code),
        ("v59_x_vel_flg", d1_vel * 64 + flg_code),
        ("v59_x_cat_flg", cat_code * 64 + flg_code),
    ]

    unique_folds = np.unique(folds)
    global_mean = float(np.mean(y))

    for name, raw_codes in cross_specs:
        codes, _ = pd.factorize(raw_codes)
        codes = codes.astype(np.int64)
        digit_feats[name] = codes.astype(np.int32)
        cat_cross_names.append(name)

        k_tr = codes[:n_tr]
        k_te = codes[n_tr:]
        n_cat = int(codes.max()) + 1
        all_cnt = np.bincount(k_tr, minlength=n_cat).astype(np.float64)
        all_sum = np.bincount(k_tr, weights=y, minlength=n_cat)

        oof_te = np.zeros(n_tr, dtype=np.float32)
        for f in unique_folds:
            val_m = folds == f
            in_cnt = all_cnt - np.bincount(k_tr[val_m], minlength=n_cat)
            in_sum = all_sum - np.bincount(k_tr[val_m], weights=y[val_m], minlength=n_cat)
            in_prior = float(np.mean(y[~val_m]))
            oof_te[val_m] = (
                (in_sum[k_tr[val_m]] + m_smooth * in_prior) / (in_cnt[k_tr[val_m]] + m_smooth)
            ).astype(np.float32)

        te_enc = ((all_sum[k_te] + m_smooth * global_mean) / (all_cnt[k_te] + m_smooth)).astype(np.float32)
        digit_feats[f"{name}_te"] = np.concatenate([oof_te, te_enc])

    df_all = pd.DataFrame(digit_feats)
    return df_all.iloc[:n_tr].reset_index(drop=True), df_all.iloc[n_tr:].reset_index(drop=True), cat_cross_names


def build_v59_feature_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    orig_df: pd.DataFrame | None = None,
    m_smooth: float = 25.0,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build complete leak-free v59 feature DataFrames for train and test."""
    y = train_df["is_fraud"].to_numpy(dtype=np.float64)
    folds = train_df["fold"].to_numpy(dtype=np.int64)

    drop_tr = [c for c in ("id", "is_fraud", "fold") if c in train_df.columns]
    drop_te = [c for c in ("id",) if c in test_df.columns]

    X_tr = engineer_features(train_df.drop(columns=drop_tr)).reset_index(drop=True)
    X_te = engineer_features(test_df.drop(columns=drop_te)).reset_index(drop=True)

    dig_tr, dig_te, dig_cats = add_decimal_digit_and_infold_te_features(
        X_tr, X_te, y=y, folds=folds, m_smooth=m_smooth
    )
    parts_tr = [X_tr, dig_tr]
    parts_te = [X_te, dig_te]

    if orig_df is not None and len(orig_df) > 0:
        ckd_tr, ckd_te = add_ckdtree_original_manifold_features(X_tr, X_te, orig_df)
        parts_tr.append(ckd_tr.reset_index(drop=True))
        parts_te.append(ckd_te.reset_index(drop=True))

    X_tr_full = pd.concat(parts_tr, axis=1)
    X_te_full = pd.concat(parts_te, axis=1)

    cat_cols = [c for c in CATEGORICAL_COLS + ["cat_card", "auth_channel", "cat_tod"] + dig_cats if c in X_tr_full.columns]
    for col in cat_cols:
        X_tr_full[col] = X_tr_full[col].astype("category")
        X_te_full[col] = X_te_full[col].astype("category")

    return X_tr_full, X_te_full, cat_cols
