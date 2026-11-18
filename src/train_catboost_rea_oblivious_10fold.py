"""Option 7: Level-1 10-Fold Full-Refit CatBoost Oblivious Trees on REA Decimal Crosses.

Trains a 10-fold Symmetric/Oblivious Tree Booster directly on the REA
decimal quantization features, collision counts, and 2-way/multi-way decimal crosses.
Supports both zero-margin standalone mode and margin-initialized residual boosting (`--init-margin`),
using `catboost` when installed or falling back to a vectorized Depth-4 Symmetric/Oblivious Newton
Histogram Booster in float64 NumPy.
Saves:
  - scratch/oof_catboost_rea_obliv10.npy (or scratch/oof_catboost_rea_obliv10_margin.npy)
  - scratch/test_catboost_rea_obliv10.npy (or scratch/test_catboost_rea_obliv10_margin.npy)
  - scratch/catboost_rea_oblivious_10fold_summary.json (or _margin_summary.json)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_var, "4")

try:
    import catboost as cb
except ImportError:
    cb = None

import numpy as np
import pandas as pd

from loop_top10_dual_engine import resolve_shared_dir, roc_auc_fast
from train_bipartite_glm_boost_10fold import (
    expit,
    find_best_goss_split,
    make_stratified_subfolds,
    quantize_features_uint8,
    select_goss_indices,
)


def fit_oblivious_depth4_goss_booster(
    B_tr: np.ndarray,
    y_tr: np.ndarray,
    init_tr: np.ndarray,
    B_eval_list: list[np.ndarray],
    init_eval_list: list[np.ndarray],
    n_rounds: int = 42,
    lr: float = 0.015,
    l2_leaf: float = 1100.0,
    colsample: float = 0.60,
    n_bins: int = 32,
    seed: int = 700,
) -> list[np.ndarray]:
    """Fit a regularized Depth-4 Symmetric/Oblivious Newton Tree Booster using GOSS splits."""
    rng = np.random.default_rng(seed)
    n_features = B_tr.shape[1]
    n_sub = max(8, int(n_features * colsample))

    goss_idx, goss_w = select_goss_indices(y_tr, init_tr, rng)
    B_goss = B_tr[goss_idx]
    y_goss = y_tr[goss_idx]
    cur_goss = init_tr[goss_idx].astype(np.float64).copy()
    cur_evals = [arr.astype(np.float64).copy() for arr in init_eval_list]

    for _ in range(n_rounds):
        p = expit(cur_goss)
        g = (y_goss - p) * goss_w
        h = (p * (1.0 - p)) * goss_w

        chosen_feats = []
        chosen_thrs = []
        leaf_code = np.zeros(len(B_goss), dtype=np.int64)

        for depth_d in range(4):
            feat_sub = rng.choice(n_features, size=n_sub, replace=False)
            n_leaves_d = 1 << depth_d
            g_res = g - np.bincount(leaf_code, weights=g, minlength=n_leaves_d)[leaf_code] / np.maximum(
                1.0, np.bincount(leaf_code, minlength=n_leaves_d)[leaf_code]
            )
            f_best, t_best, _ = find_best_goss_split(B_goss, g_res, h, feat_sub, n_bins=n_bins, l2_leaf=l2_leaf)
            if f_best < 0:
                f_best, t_best, _ = find_best_goss_split(B_goss, g, h, feat_sub, n_bins=n_bins, l2_leaf=l2_leaf)
            if f_best < 0:
                break
            chosen_feats.append(f_best)
            chosen_thrs.append(t_best)
            leaf_code = (leaf_code << 1) | (B_goss[:, f_best] > t_best).astype(np.int64)

        if len(chosen_feats) < 4:
            break

        g_leaf = np.bincount(leaf_code, weights=g, minlength=16)
        h_leaf = np.bincount(leaf_code, weights=h, minlength=16)
        v_leaf = lr * (g_leaf / (h_leaf + l2_leaf))
        cur_goss += v_leaf[leaf_code]

        for idx_e, B_e in enumerate(B_eval_list):
            lc_e = (
                ((B_e[:, chosen_feats[0]] > chosen_thrs[0]).astype(np.int64) << 3)
                | ((B_e[:, chosen_feats[1]] > chosen_thrs[1]).astype(np.int64) << 2)
                | ((B_e[:, chosen_feats[2]] > chosen_thrs[2]).astype(np.int64) << 1)
                | (B_e[:, chosen_feats[3]] > chosen_thrs[3]).astype(np.int64)
            )
            cur_evals[idx_e] += v_leaf[lc_e]

    return cur_evals


def build_rea_decimal_features(
    full_df: pd.DataFrame,
    y: np.ndarray | None = None,
    folds: np.ndarray | None = None,
    n_tr: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build REA decimal modulo features, exact collision counts, decimal crosses, and OOF EB encodings."""
    decimal_cols = [
        "merchant_risk_score",
        "velocity_score",
        "hours_since_last_txn",
        "amount_usd",
        "distance_from_home_km",
        "account_balance_usd",
    ]

    feats: dict[str, np.ndarray] = {}
    cat_cols: list[str] = []

    for c in decimal_cols:
        vals = full_df[c].values.astype(np.float64)
        d1 = (np.floor(np.abs(vals) * 10.0 + 1e-6).astype(np.int64)) % 10
        d2 = (np.rint(np.abs(vals) * 100.0).astype(np.int64)) % 100
        feats[f"d1_{c}"] = d1
        cat_cols.append(f"d1_{c}")
        feats[f"d2_{c}_is0"] = (d2 == 0).astype(np.float32)
        feats[f"d2_{c}_is99"] = (d2 == 99).astype(np.float32)

        val_codes, _ = pd.factorize(vals)
        val_counts = np.bincount(val_codes)[val_codes].astype(np.float32)
        feats[f"exact_{c}_count"] = np.log1p(val_counts)

    flag_cols = [
        "is_foreign_transaction",
        "is_new_merchant",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt",
    ]
    flags_mask = np.zeros(len(full_df), dtype=np.int64)
    for b_i, fc in enumerate(flag_cols):
        flags_mask |= full_df[fc].astype(np.int64).values << b_i

    cat_code = pd.factorize(full_df["merchant_category"].astype(str))[0].astype(np.int64)
    chn_code = pd.factorize(full_df["channel"].astype(str))[0].astype(np.int64)
    tod_code = pd.factorize(full_df["time_of_day_hour"].values)[0].astype(np.int64)
    flg_code = pd.factorize(flags_mask)[0].astype(np.int64)

    d1_mrk = feats["d1_merchant_risk_score"]
    d1_vel = feats["d1_velocity_score"]
    d1_hrs = feats["d1_hours_since_last_txn"]
    d1_amt = feats["d1_amount_usd"]
    d1_dst = feats["d1_distance_from_home_km"]
    d1_bal = feats["d1_account_balance_usd"]

    cross_specs = [
        ("d1_mrk_x_vel", d1_mrk * 10 + d1_vel),
        ("d1_hrs_x_vel", d1_hrs * 10 + d1_vel),
        ("d1_mrk_x_hrs", d1_mrk * 10 + d1_hrs),
        ("d1_amt_x_vel", d1_amt * 10 + d1_vel),
        ("d1_dst_x_mrk", d1_dst * 10 + d1_mrk),
        ("d1_bal_x_mrk", d1_bal * 10 + d1_mrk),
        ("d1_bal_x_vel", d1_bal * 10 + d1_vel),
        ("d1_amt_x_hrs", d1_amt * 10 + d1_hrs),
        ("d1_dst_x_vel", d1_dst * 10 + d1_vel),
        ("d1_mrk_x_cat", d1_mrk * 20 + cat_code),
        ("d1_vel_x_chn", d1_vel * 10 + chn_code),
        ("d1_hrs_x_tod", d1_hrs * 30 + tod_code),
        ("d1_mrk_x_flg", d1_mrk * 64 + flg_code),
        ("d1_vel_x_flg", d1_vel * 64 + flg_code),
    ]

    for name, arr in cross_specs:
        codes, _ = pd.factorize(arr)
        feats[name] = codes.astype(np.int64)
        cat_cols.append(name)

    if y is not None and folds is not None and n_tr is not None:
        global_mean = float(np.mean(y))
        for name, _ in cross_specs[:8]:
            k_all = feats[name]
            k_tr = k_all[:n_tr]
            k_te = k_all[n_tr:]
            ncat = int(k_all.max()) + 1
            all_cnt = np.bincount(k_tr, minlength=ncat).astype(np.float64)
            all_sum = np.bincount(k_tr, weights=y, minlength=ncat)
            eb_oof = np.zeros(n_tr, dtype=np.float32)
            for f in range(5):
                m = folds == f
                in_cnt = all_cnt - np.bincount(k_tr[m], minlength=ncat)
                in_sum = all_sum - np.bincount(k_tr[m], weights=y[m], minlength=ncat)
                eb_oof[m] = ((in_sum[k_tr[m]] + 25.0 * global_mean) / (in_cnt[k_tr[m]] + 25.0)).astype(np.float32)
            eb_te = ((all_sum[k_te] + 25.0 * global_mean) / (all_cnt[k_te] + 25.0)).astype(np.float32)
            feats[f"{name}_eb"] = np.concatenate([eb_oof, eb_te])

    X_df = pd.DataFrame(feats)
    return X_df, cat_cols


def train_catboost_rea_oblivious_10fold(init_margin: bool = False) -> dict:
    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    data_dir = resolve_shared_dir(root, "data")
    scratch_dir = resolve_shared_dir(root, "scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    mode_str = "MARGIN-INITIALIZED" if init_margin else "ZERO-MARGIN STANDALONE"
    print(f"OPTION 7: 10-FOLD FULL-REFIT CATBOOST OBLIVIOUS TREES ON REA DECIMAL CROSSES ({mode_str})")
    print("=" * 96)

    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")
    y = train_df["is_fraud"].values.astype(np.float64)
    folds = train_df["fold"].values.astype(np.int64)
    subfolds10 = make_stratified_subfolds(y, folds)
    n_tr = len(y)
    n_te = len(test_df)

    # Optional margin initialization
    z_base_tr = np.full(n_tr, -4.075, dtype=np.float64)
    z_base_te = np.full(n_te, -4.075, dtype=np.float64)
    if init_margin:
        v44_oof_path = scratch_dir / "loop_v44_leakfree_oof.npy"
        v44_te_path = scratch_dir / "loop_v44_leakfree_test.npy"
        if not v44_oof_path.exists():
            v44_oof_path = scratch_dir / "loop_v43_leakfree_oof.npy"
            v44_te_path = scratch_dir / "loop_v43_leakfree_test.npy"
        if not v44_oof_path.exists():
            v44_oof_path = scratch_dir / "loop_v42_leakfree_oof.npy"
            v44_te_path = scratch_dir / "loop_v42_leakfree_test.npy"

        base_tr_raw = np.load(v44_oof_path).astype(np.float64)
        r_tr = pd.Series(base_tr_raw).rank(pct=True).values
        u_tr = np.clip(r_tr, 1e-6, 1.0 - 1e-6)
        z_base_tr = 1.65 * np.log(u_tr / (1.0 - u_tr)) - 5.15

        if v44_te_path.exists():
            base_te_raw = np.load(v44_te_path).astype(np.float64)
            r_te = pd.Series(base_te_raw).rank(pct=True).values
            u_te = np.clip(r_te, 1e-6, 1.0 - 1e-6)
            z_base_te = 1.65 * np.log(u_te / (1.0 - u_te)) - 5.15
        print(f"Loaded base margin for initialization (tr min={z_base_tr.min():.2f}, max={z_base_tr.max():.2f})")

    drop_tr = [c for c in ["id", "is_fraud", "fold"] if c in train_df.columns]
    full_df = pd.concat([train_df.drop(columns=drop_tr), test_df.drop(columns=["id"])], ignore_index=True)

    X_df, cat_cols = build_rea_decimal_features(full_df, y=y, folds=folds, n_tr=n_tr)
    X_tr = X_df.iloc[:n_tr].copy()
    X_te = X_df.iloc[n_tr:].copy()
    print(f"Constructed {X_df.shape[1]} REA features ({len(cat_cols)} categorical crosses) for Oblivious Booster.")

    oof_preds = np.zeros(n_tr, dtype=np.float64)
    test_foldavg = np.zeros(n_te, dtype=np.float64)
    fold_aucs: list[float] = []

    if cb is not None:
        test_pool = (
            cb.Pool(X_te, baseline=z_base_te, cat_features=cat_cols)
            if init_margin
            else cb.Pool(X_te, cat_features=cat_cols)
        )
        for f10 in range(10):
            t_f = time.time()
            val_m = subfolds10 == f10
            trn_m = ~val_m
            trn_pool = (
                cb.Pool(X_tr.iloc[trn_m], y[trn_m], baseline=z_base_tr[trn_m], cat_features=cat_cols)
                if init_margin
                else cb.Pool(X_tr.iloc[trn_m], y[trn_m], cat_features=cat_cols)
            )
            val_pool = (
                cb.Pool(X_tr.iloc[val_m], y[val_m], baseline=z_base_tr[val_m], cat_features=cat_cols)
                if init_margin
                else cb.Pool(X_tr.iloc[val_m], y[val_m], cat_features=cat_cols)
            )
            model = cb.CatBoostClassifier(
                iterations=75,
                depth=4,
                grow_policy="SymmetricTree",
                learning_rate=0.06,
                l2_leaf_reg=5.0,
                loss_function="Logloss",
                eval_metric="AUC",
                thread_count=4,
                verbose=0,
                random_seed=700 + f10,
            )
            model.fit(trn_pool)
            val_pred = model.predict_proba(val_pool)[:, 1]
            oof_preds[val_m] = val_pred
            te_pred = model.predict_proba(test_pool)[:, 1]
            test_foldavg += te_pred / 10.0
            f_auc = roc_auc_fast(y[val_m], val_pred)
            fold_aucs.append(round(f_auc, 6))
            print(f"[{time.time() - t0:5.1f}s] Fold {f10:2d} done in {time.time() - t_f:4.1f}s | Val AUC = {f_auc:.6f}")

        full_trn_pool = (
            cb.Pool(X_tr, y, baseline=z_base_tr, cat_features=cat_cols)
            if init_margin
            else cb.Pool(X_tr, y, cat_features=cat_cols)
        )
        refit_model = cb.CatBoostClassifier(
            iterations=85,
            depth=4,
            grow_policy="SymmetricTree",
            learning_rate=0.055,
            l2_leaf_reg=5.0,
            loss_function="Logloss",
            eval_metric="AUC",
            thread_count=4,
            verbose=0,
            random_seed=777,
        )
        refit_model.fit(full_trn_pool)
        test_refit = refit_model.predict_proba(test_pool)[:, 1]
    else:
        B_tr, B_te = quantize_features_uint8(
            X_tr.values.astype(np.float32), X_te.values.astype(np.float32), n_bins=32
        )
        for f10 in range(10):
            t_f = time.time()
            val_m = subfolds10 == f10
            trn_m = ~val_m
            val_z, te_z = fit_oblivious_depth4_goss_booster(
                B_tr[trn_m],
                y[trn_m],
                z_base_tr[trn_m],
                [B_tr[val_m], B_te],
                [z_base_tr[val_m], z_base_te],
                n_rounds=42,
                lr=0.015,
                l2_leaf=1150.0,
                colsample=0.60,
                n_bins=32,
                seed=700 + f10,
            )
            oof_preds[val_m] = expit(val_z)
            test_foldavg += expit(te_z) / 10.0
            f_auc = roc_auc_fast(y[val_m], oof_preds[val_m])
            fold_aucs.append(round(f_auc, 6))
            print(f"[{time.time() - t0:5.1f}s] Fold {f10:2d} done in {time.time() - t_f:4.1f}s | Val AUC = {f_auc:.6f}")

        (te_z_refit,) = fit_oblivious_depth4_goss_booster(
            B_tr,
            y,
            z_base_tr,
            [B_te],
            [z_base_te],
            n_rounds=46,
            lr=0.015,
            l2_leaf=1150.0,
            colsample=0.60,
            n_bins=32,
            seed=777,
        )
        test_refit = expit(te_z_refit)

    test_consensus = 0.65 * test_refit + 0.35 * test_foldavg
    total_oof_auc = roc_auc_fast(y, oof_preds)
    print("-" * 96)
    print(f"10-Fold CatBoost Oblivious Trees OOF ROC AUC : {total_oof_auc:.6f}")
    print(f"Per-Fold AUCs                               : {fold_aucs}")
    print("-" * 96)

    oof_save_name = "oof_catboost_rea_obliv10_margin.npy" if init_margin else "oof_catboost_rea_obliv10.npy"
    test_save_name = "test_catboost_rea_obliv10_margin.npy" if init_margin else "test_catboost_rea_obliv10.npy"
    summary_save_name = (
        "catboost_rea_oblivious_10fold_margin_summary.json"
        if init_margin
        else "catboost_rea_oblivious_10fold_summary.json"
    )

    np.save(scratch_dir / oof_save_name, oof_preds.astype(np.float32))
    np.save(scratch_dir / test_save_name, test_consensus.astype(np.float32))

    summary = {
        "model": "CatBoost Oblivious Trees on REA Decimal Crosses (10-Fold)",
        "init_margin": init_margin,
        "grow_policy": "SymmetricTree",
        "depth": 4,
        "n_folds": 10,
        "features": list(X_df.columns),
        "cat_features": cat_cols,
        "oof_auc": round(total_oof_auc, 6),
        "fold_aucs": fold_aucs,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (scratch_dir / summary_save_name).write_text(json.dumps(summary, indent=2) + "\n")

    print(f"CATBOOST OBLIVIOUS TREES COMPLETE in {time.time() - t0:.1f}s")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--init-margin",
        action="store_true",
        help="Initialize CatBoost trees from calibrated base log-odds margin instead of 0.",
    )
    args = parser.parse_args()
    train_catboost_rea_oblivious_10fold(init_margin=args.init_margin)
