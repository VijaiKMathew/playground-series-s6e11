#!/usr/bin/env python3
"""Swarm Worker 3 — v60 GPU Bundle 1: Clean 2-Stage GLM-Start GBDT, Oblivious CatBoost & XGBRanker.

Fixes F-02 (eliminates stale Nov 17 v44 margin leakage), F-07 (wires src/features_v59.py with
features.py + cKDTree original-20k manifold + GReaT decimal digit TE), and F-08 (trains genuinely
new canonical-5-fold base paradigms):
1. Clean fold-isolated Newton-Cholesky GLM base margin (`v60_glm_base`).
2. `v60_lgb_glmstart_l4`: 5-fold LightGBM (num_leaves=4, colsample=0.45) boosted from clean GLM margin.
3. `v60_catb_obliv_d5`: Native GPU/CPU CatBoost SymmetricTree depth-5 with native digit-cross cats.
4. `v60_xgb_depth3`: Depth-3 XGBoost hist with strong L2 regularization (reg_lambda=50).
5. `v60_xgb_ranker_pairwise`: Pairwise ranking XGBRanker directly optimizing ROC-AUC concordance.

All outputs are saved as `scratch/oof_v60_*.npy` and `scratch/test_v60_*.npy` so
`src/vault_loader_v59.py` auto-discovers them on the next Track B run.
Supports `--preflight` (1-fold smoke run) per Bundled GPU Resource Guard.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features_v59 import build_v59_feature_matrices
from src.guardrails.pipeline_auditor import audit_canonical_folds
from src.vault_loader_v59 import resolve_shared_dir


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_clean_glm_base_margins(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    run_folds: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit strictly fold-isolated Newton-Cholesky GLM base margins on numeric/TE columns."""
    num_cols = [c for c in X_tr.columns if str(X_tr[c].dtype) != "category"]
    X_tr_num = np.nan_to_num(X_tr[num_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X_te_num = np.nan_to_num(X_te[num_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    oof_margin = np.zeros(len(y), dtype=np.float64)
    test_margin = np.zeros(len(X_te), dtype=np.float64)

    for f in run_folds:
        val_m = folds == f
        trn_m = ~val_m
        scaler = StandardScaler()
        X_trn_s = scaler.fit_transform(X_tr_num[trn_m])
        X_val_s = scaler.transform(X_tr_num[val_m])
        X_te_s = scaler.transform(X_te_num)

        glm = LogisticRegression(C=0.25, solver="newton-cholesky", max_iter=200, random_state=42 + f)
        glm.fit(X_trn_s, y[trn_m])
        oof_margin[val_m] = glm.decision_function(X_val_s)
        test_margin += glm.decision_function(X_te_s) / len(run_folds)

    return oof_margin, test_margin


def run_gpu_bundle1(preflight: bool = False, use_gpu: bool = True) -> dict:
    import catboost as cb
    import lightgbm as lgb
    import xgboost as xgb

    t0 = time.time()
    data_dir = resolve_shared_dir(REPO_ROOT, "data")
    scratch_dir = resolve_shared_dir(REPO_ROOT, "scratch")
    reports_dir = REPO_ROOT / "reports"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")
    orig_path = data_dir / "original" / "credit_card_fraud_2026.csv"
    orig_df = pd.read_csv(orig_path) if orig_path.exists() else None

    y = train_df["is_fraud"].to_numpy(dtype=np.float64)
    folds = train_df["fold"].to_numpy(dtype=np.int64)
    audit_canonical_folds(folds, expected_len=len(y), min_folds=5)

    X_tr, X_te, cat_cols = build_v59_feature_matrices(train_df, test_df, orig_df=orig_df)
    run_folds = [0] if preflight else [0, 1, 2, 3, 4]
    n_tr, n_te = len(train_df), len(test_df)

    # 1. Clean GLM base margin
    oof_glm, te_glm = fit_clean_glm_base_margins(X_tr, X_te, y, folds, run_folds)
    val_mask_all = np.isin(folds, run_folds)
    glm_auc = float(roc_auc_score(y[val_mask_all], oof_glm[val_mask_all]))
    print(f"[Bundle 1] Clean GLM Base OOF AUC ({len(run_folds)} folds): {glm_auc:.6f}")

    # Numeric-encoded copy for XGBoost
    X_tr_xgb = X_tr.copy()
    X_te_xgb = X_te.copy()
    for c in cat_cols:
        X_tr_xgb[c] = X_tr_xgb[c].cat.codes.astype(np.int32)
        X_te_xgb[c] = X_te_xgb[c].cat.codes.astype(np.int32)

    oof_lgb, te_lgb = np.zeros(n_tr), np.zeros(n_te)
    oof_cat, te_cat = np.zeros(n_tr), np.zeros(n_te)
    oof_xgb, te_xgb = np.zeros(n_tr), np.zeros(n_te)
    oof_rnk, te_rnk = np.zeros(n_tr), np.zeros(n_te)

    n_est_lgb = 150 if preflight else 3500
    n_est_cat = 200 if preflight else 4500
    n_est_xgb = 150 if preflight else 3000

    for f in run_folds:
        val_m = folds == f
        trn_m = ~val_m

        # 2. GLM-Start Shallow LightGBM (4 leaves)
        model_lgb = lgb.LGBMClassifier(
            num_leaves=4,
            learning_rate=0.025,
            n_estimators=n_est_lgb,
            min_child_samples=150,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.45,
            reg_alpha=5.0,
            reg_lambda=25.0,
            random_state=100 + f,
            n_jobs=-1,
            verbose=-1,
        )
        model_lgb.fit(
            X_tr.iloc[trn_m],
            y[trn_m],
            init_score=oof_glm[trn_m],
            eval_set=[(X_tr.iloc[val_m], y[val_m])],
            eval_init_score=[oof_glm[val_m]],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        oof_lgb[val_m] = sigmoid(oof_glm[val_m] + model_lgb.predict(X_tr.iloc[val_m], raw_score=True))
        te_lgb += sigmoid(te_glm + model_lgb.predict(X_te, raw_score=True)) / len(run_folds)

        # 3. Clean Native Oblivious CatBoost (depth 5, NO stale v44 margin)
        cat_X_tr = X_tr.copy()
        cat_X_te = X_te.copy()
        for c in cat_cols:
            cat_X_tr[c] = cat_X_tr[c].astype(str)
            cat_X_te[c] = cat_X_te[c].astype(str)
        trn_pool = cb.Pool(cat_X_tr.iloc[trn_m], y[trn_m], cat_features=cat_cols)
        val_pool = cb.Pool(cat_X_tr.iloc[val_m], y[val_m], cat_features=cat_cols)
        te_pool = cb.Pool(cat_X_te, cat_features=cat_cols)
        model_cat = cb.CatBoostClassifier(
            iterations=n_est_cat,
            depth=5,
            grow_policy="SymmetricTree",
            learning_rate=0.035,
            l2_leaf_reg=12.0,
            eval_metric="AUC",
            task_type="GPU" if use_gpu else "CPU",
            random_seed=200 + f,
            verbose=0,
        )
        model_cat.fit(trn_pool, eval_set=val_pool, early_stopping_rounds=200, verbose=False)
        oof_cat[val_m] = model_cat.predict_proba(val_pool)[:, 1]
        te_cat += model_cat.predict_proba(te_pool)[:, 1] / len(run_folds)

        # 4. Depth-3 XGBoost Hist
        model_xgb = xgb.XGBClassifier(
            max_depth=3,
            learning_rate=0.025,
            n_estimators=n_est_xgb,
            subsample=0.8,
            colsample_bytree=0.45,
            reg_lambda=50.0,
            reg_alpha=5.0,
            tree_method="hist",
            device="cuda" if use_gpu else "cpu",
            eval_metric="auc",
            early_stopping_rounds=150,
            random_state=300 + f,
        )
        model_xgb.fit(
            X_tr_xgb.iloc[trn_m],
            y[trn_m],
            base_margin=oof_glm[trn_m],
            eval_set=[(X_tr_xgb.iloc[val_m], y[val_m])],
            base_margin_eval_set=[oof_glm[val_m]],
            verbose=False,
        )
        oof_xgb[val_m] = model_xgb.predict_proba(X_tr_xgb.iloc[val_m], base_margin=oof_glm[val_m])[:, 1]
        te_xgb += model_xgb.predict_proba(X_te_xgb, base_margin=te_glm)[:, 1] / len(run_folds)

        # 5. Pairwise XGBRanker (direct ROC-AUC concordance objective)
        # Group into balanced 1024-row query blocks for tractable pairwise ranking
        n_trn_f = int(trn_m.sum())
        qid_trn = np.arange(n_trn_f) // 1024
        qid_val = np.arange(int(val_m.sum())) // 1024
        model_rnk = xgb.XGBRanker(
            objective="rank:pairwise",
            max_depth=3,
            learning_rate=0.03,
            n_estimators=150 if preflight else 2000,
            subsample=0.8,
            colsample_bytree=0.45,
            reg_lambda=40.0,
            tree_method="hist",
            device="cuda" if use_gpu else "cpu",
            random_state=400 + f,
        )
        model_rnk.fit(X_tr_xgb.iloc[trn_m], y[trn_m], qid=qid_trn, verbose=False)
        oof_rnk[val_m] = model_rnk.predict(X_tr_xgb.iloc[val_m])
        te_rnk += model_rnk.predict(X_te_xgb) / len(run_folds)

    scores = {
        "v60_glm_base": round(glm_auc, 6),
        "v60_lgb_glmstart_l4": round(float(roc_auc_score(y[val_mask_all], oof_lgb[val_mask_all])), 6),
        "v60_catb_obliv_d5": round(float(roc_auc_score(y[val_mask_all], oof_cat[val_mask_all])), 6),
        "v60_xgb_depth3": round(float(roc_auc_score(y[val_mask_all], oof_xgb[val_mask_all])), 6),
        "v60_xgb_ranker_pairwise": round(float(roc_auc_score(y[val_mask_all], oof_rnk[val_mask_all])), 6),
    }

    if not preflight:
        for name, oof_a, te_a in [
            ("v60_lgb_glmstart_l4", oof_lgb, te_lgb),
            ("v60_catb_obliv_d5", oof_cat, te_cat),
            ("v60_xgb_depth3", oof_xgb, te_xgb),
            ("v60_xgb_ranker_pairwise", oof_rnk, te_rnk),
        ]:
            np.save(scratch_dir / f"oof_{name}.npy", oof_a.astype(np.float32))
            np.save(scratch_dir / f"test_{name}.npy", te_a.astype(np.float32))

    summary = {
        "bundle": "v60_gpu_bundle1_glm_gbdt",
        "preflight": preflight,
        "n_features": int(X_tr.shape[1]),
        "scores": scores,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (reports_dir / "v60_gpu_bundle1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Bundle 1 Complete] {scores} ({summary['elapsed_seconds']}s)")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Run 1-fold fast smoke check before GPU launch.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution instead of CUDA GPU.")
    args = parser.parse_args()
    run_gpu_bundle1(preflight=args.preflight, use_gpu=not args.cpu)
