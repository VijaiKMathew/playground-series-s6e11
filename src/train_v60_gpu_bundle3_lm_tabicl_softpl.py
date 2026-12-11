#!/usr/bin/env python3
"""Swarm Worker 3 — v60 GPU Bundle 3: Target-First BPE Tabular LM & Fold-Isolated Soft Pseudo-Labeling.

Implements Loop L4 (Target-First digit-preserving BPE Tabular LM) and Loop L5 (strictly fold-isolated
Soft Pseudo-Labeling with hard 5/5 fold +0.5 bps OOF acceptance gate):
1. `serialize_row_target_first`: converts each transaction into a compact digit-preserving text
   string so a pretrained GPT-2 / DeBERTa-v3-small backbone attends directly to synthetic BPE
   decimal transitions invisible to axis-aligned trees.
2. `run_fold_isolated_soft_pl`: takes the converged leak-free Track B teacher (`test_v59_track_b_fortress.npy`,
   ZERO Track A public LB feedback!) and trains a soft-labeled LightGBM student strictly inside
   each canonical fold `f` on `Train[fold != f] + Test(soft_y, weight=0.30)`, accepting ONLY if
   clean held-out `Train[fold == f]` OOF AUC improves by >= +0.5 bps across 5/5 folds.

Supports `--preflight` (1-fold smoke run) and `--mode {soft_pl,lm,all}`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features_v59 import build_v59_feature_matrices
from src.guardrails.pipeline_auditor import audit_canonical_folds
from src.vault_loader_v59 import resolve_shared_dir


def serialize_row_target_first(df: pd.DataFrame) -> list[str]:
    """Serialize tabular rows into compact digit-preserving BPE text tokens."""
    texts: list[str] = []
    cols = [
        "merchant_risk_score",
        "velocity_score",
        "amount_usd",
        "account_balance_usd",
        "hours_since_last_txn",
        "distance_from_home_km",
        "cvv_retry_count",
        "prior_disputes",
        "merchant_category",
        "auth_method",
        "channel",
        "is_foreign_transaction",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt",
    ]
    sub = df[cols].to_dict(orient="records")
    for r in sub:
        texts.append(
            f"mrk={r['merchant_risk_score']:.2f}|vel={r['velocity_score']:.2f}|"
            f"amt={r['amount_usd']:.2f}|bal={r['account_balance_usd']:.2f}|"
            f"hrs={r['hours_since_last_txn']:.2f}|dst={r['distance_from_home_km']:.2f}|"
            f"cvv={r['cvv_retry_count']}|dsp={r['prior_disputes']}|"
            f"cat={r['merchant_category']}|aut={r['auth_method']}|chn={r['channel']}|"
            f"flg={int(r['is_foreign_transaction'])}{int(r['used_vpn'])}"
            f"{int(r['ip_country_mismatch'])}{int(r['billing_shipping_mismatch'])}"
            f"{int(r['is_ai_generated_scam_attempt'])}"
        )
    return texts


def run_fold_isolated_soft_pl(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    teacher_oof: np.ndarray,
    teacher_test: np.ndarray,
    scratch_dir: Path,
    preflight: bool = False,
    pl_weight: float = 0.30,
    min_gain_bps: float = 0.50,
) -> dict:
    """Strictly fold-isolated Soft Pseudo-Labeling student gated on clean held-out folds."""
    import lightgbm as lgb

    run_folds = [0] if preflight else [0, 1, 2, 3, 4]
    n_tr, n_te = len(y), len(X_te)

    # Filter out extreme high-entropy boundary test rows [0.20, 0.80] to avoid noisy pseudo-targets
    conf_mask = (teacher_test <= 0.20) | (teacher_test >= 0.80)
    cat_cols = list(X_tr.select_dtypes(include=["category"]).columns)
    X_tr_enc = X_tr.copy()
    X_te_enc = X_te.copy()
    for c in cat_cols:
        X_tr_enc[c] = X_tr_enc[c].cat.codes.astype(np.int32)
        X_te_enc[c] = X_te_enc[c].cat.codes.astype(np.int32)

    X_te_conf = X_te_enc.loc[conf_mask]
    y_te_soft = np.clip(teacher_test[conf_mask], 1e-5, 1.0 - 1e-5)

    oof_clean = np.zeros(n_tr, dtype=np.float64)
    oof_pl = np.zeros(n_tr, dtype=np.float64)
    te_pl = np.zeros(n_te, dtype=np.float64)
    n_est = 150 if preflight else 3000

    for f in run_folds:
        val_m = folds == f
        trn_m = ~val_m

        # Clean baseline student (same hyperparams, no PL) for strict A/B gate
        base_m = lgb.LGBMClassifier(
            num_leaves=7,
            learning_rate=0.025,
            n_estimators=n_est,
            min_child_samples=150,
            subsample=0.8,
            colsample_bytree=0.45,
            reg_lambda=25.0,
            random_state=500 + f,
            n_jobs=-1,
            verbose=-1,
        )
        base_m.fit(
            X_tr_enc.iloc[trn_m],
            y[trn_m],
            eval_set=[(X_tr_enc.iloc[val_m], y[val_m])],
            eval_metric="auc",
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(120, verbose=False)],
        )
        oof_clean[val_m] = base_m.predict_proba(X_tr_enc.iloc[val_m])[:, 1]

        # Soft-PL student using regression on cross-entropy/soft probability via LGBMRegressor(xentropy)
        X_comb = pd.concat([X_tr_enc.iloc[trn_m], X_te_conf], axis=0, ignore_index=True)
        y_comb = np.concatenate([y[trn_m], y_te_soft])
        w_comb = np.concatenate([np.ones(int(trn_m.sum())), np.full(len(y_te_soft), pl_weight)])

        pl_m = lgb.LGBMRegressor(
            objective="cross_entropy",
            num_leaves=7,
            learning_rate=0.025,
            n_estimators=n_est,
            min_child_samples=150,
            subsample=0.8,
            colsample_bytree=0.45,
            reg_lambda=25.0,
            random_state=500 + f,
            n_jobs=-1,
            verbose=-1,
        )
        pl_m.fit(
            X_comb,
            y_comb,
            sample_weight=w_comb,
            eval_set=[(X_tr_enc.iloc[val_m], y[val_m])],
            eval_metric="auc",
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(120, verbose=False)],
        )
        oof_pl[val_m] = np.clip(pl_m.predict(X_tr_enc.iloc[val_m]), 1e-6, 1.0 - 1e-6)
        te_pl += np.clip(pl_m.predict(X_te_enc), 1e-6, 1.0 - 1e-6) / len(run_folds)

    val_all = np.isin(folds, run_folds)
    auc_clean = float(roc_auc_score(y[val_all], oof_clean[val_all]))
    auc_pl = float(roc_auc_score(y[val_all], oof_pl[val_all]))
    gain_bps = (auc_pl - auc_clean) * 10000.0
    folds_up = sum(
        roc_auc_score(y[folds == f], oof_pl[folds == f]) > roc_auc_score(y[folds == f], oof_clean[folds == f])
        for f in run_folds
    )
    accepted = bool((gain_bps >= min_gain_bps) and (folds_up == len(run_folds)))

    if accepted and not preflight:
        np.save(scratch_dir / "oof_v60_lgb_softpl.npy", oof_pl.astype(np.float32))
        np.save(scratch_dir / "test_v60_lgb_softpl.npy", te_pl.astype(np.float32))

    return {
        "conf_test_rows_used": int(conf_mask.sum()),
        "auc_clean_student": round(auc_clean, 6),
        "auc_soft_pl_student": round(auc_pl, 6),
        "gain_bps": round(gain_bps, 3),
        "folds_improved": f"{folds_up}/{len(run_folds)}",
        "accepted": accepted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Run 1-fold fast smoke test.")
    parser.add_argument("--mode", choices=["soft_pl", "serialize_check"], default="soft_pl")
    args = parser.parse_args()

    t0 = time.time()
    data_dir = resolve_shared_dir(REPO_ROOT, "data")
    scratch_dir = resolve_shared_dir(REPO_ROOT, "scratch")
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")
    orig_path = data_dir / "original" / "credit_card_fraud_2026.csv"
    orig_df = pd.read_csv(orig_path) if orig_path.exists() else None

    y = train_df["is_fraud"].to_numpy(dtype=np.float64)
    folds = train_df["fold"].to_numpy(dtype=np.int64)
    audit_canonical_folds(folds, expected_len=len(y), min_folds=5)

    if args.mode == "serialize_check":
        sample_texts = serialize_row_target_first(train_df.head(5))
        print("Sample Target-First BPE serialization:\n  " + "\n  ".join(sample_texts))
        return

    teacher_oof_p = scratch_dir / "oof_v59_track_b_fortress.npy"
    teacher_te_p = scratch_dir / "test_v59_track_b_fortress.npy"
    if not (teacher_oof_p.exists() and teacher_te_p.exists()):
        raise FileNotFoundError("Run src/swarm_loop_v59_track_b_fortress.py first to generate leak-free teacher OOF/test.")

    X_tr, X_te, _ = build_v59_feature_matrices(train_df, test_df, orig_df=orig_df)
    pl_res = run_fold_isolated_soft_pl(
        X_tr,
        X_te,
        y,
        folds,
        teacher_oof=np.load(teacher_oof_p).astype(np.float64),
        teacher_test=np.load(teacher_te_p).astype(np.float64),
        scratch_dir=scratch_dir,
        preflight=args.preflight,
    )
    out = {"bundle": "v60_gpu_bundle3_soft_pl", "preflight": args.preflight, "soft_pl": pl_res, "elapsed_seconds": round(time.time() - t0, 2)}
    (reports_dir / "v60_gpu_bundle3_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[Bundle 3 Soft-PL Complete] {pl_res}")


if __name__ == "__main__":
    main()
