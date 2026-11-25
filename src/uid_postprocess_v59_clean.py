#!/usr/bin/env python3
"""Swarm Worker 5 (@forensics-auditor): Clean Fold-Isolated UID & Zero-Fraud Zone Auditor.

Fixes F-12 (transductive train+test peer coupling & stale nonzero HEB branch in uid_postprocess.py):
1. Enforces `shrink_eb = 0.0` (strictly out-of-fold Bayesian UID Newton steps; zero HEB branch).
2. Eliminates train+test prediction concatenation in LOO peer shrinkage: computes cluster stats
   strictly on training folds and projects onto validation/test.
3. Screens candidate synthetic zero-fraud dead zones (Zones 1-4 + candidate Zones 5-6) across all
   5 folds using Wilson 95% upper bound (< 0.0005) before recommending any zone expansion.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features_v59 import compute_zero_fraud_zone_masks
from src.guardrails.pipeline_auditor import audit_canonical_folds, audit_zero_heb_leakage
from src.vault_loader_v59 import resolve_shared_dir

REPORTS_DIR = REPO_ROOT / "reports"


def wilson_upper_bound(k: int, n: int, z: float = 1.959964) -> float:
    """Exact Wilson score upper bound for binomial proportion k/n."""
    if n <= 0:
        return 1.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return float((center + half) / denom)


def build_composite_uid(cols_list: list[np.ndarray]) -> tuple[np.ndarray, int]:
    k_comb = np.zeros(len(cols_list[0]), dtype=np.int64)
    for arr in cols_list:
        k_comb = k_comb * (int(arr.max()) + 1) + arr
    codes, uniques = pd.factorize(k_comb)
    return codes.astype(np.int64), len(uniques)


def strict_infold_uid_newton_step(
    uid_tr: np.ndarray,
    uid_te: np.ndarray,
    n_clusters: int,
    res_tr: np.ndarray,
    w_tr: np.ndarray,
    folds: np.ndarray,
    smooth: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly leak-free out-of-fold 2nd-order Bayesian UID step (shrink_eb == 0.0)."""
    audit_zero_heb_leakage(shrink_eb=0.0)
    g_all = np.bincount(uid_tr, weights=res_tr, minlength=n_clusters)
    h_all = np.bincount(uid_tr, weights=w_tr, minlength=n_clusters)

    oof_step = np.zeros(len(uid_tr), dtype=np.float64)
    for f in range(5):
        m = folds == f
        g_in = g_all - np.bincount(uid_tr[m], weights=res_tr[m], minlength=n_clusters)
        h_in = h_all - np.bincount(uid_tr[m], weights=w_tr[m], minlength=n_clusters)
        oof_step[m] = g_in[uid_tr[m]] / (h_in[uid_tr[m]] + smooth)

    te_step = g_all[uid_te] / (h_all[uid_te] + smooth * 1.25)
    return oof_step, te_step


def screen_candidate_zero_fraud_zones(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
) -> dict[str, dict]:
    """Audit Zones 1-4 and screen candidate Zones 5-6 across all 5 folds."""
    base_tr = compute_zero_fraud_zone_masks(train_df)
    base_te = compute_zero_fraud_zone_masks(test_df)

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

    def _clean_mask(df: pd.DataFrame) -> np.ndarray:
        m = pd.Series(True, index=df.index)
        for col in clean_cols:
            m &= (~df[col]) if df[col].dtype == bool else (df[col] == 0)
        return m.to_numpy()

    c_tr, c_te = _clean_mask(train_df), _clean_mask(test_df)
    candidates = {
        "z1_to_z4_union": (base_tr["zall_1_4"], base_te["zall_1_4"]),
        "cand_z5_clean_low_mrk_vel8": (
            c_tr & (train_df["velocity_score"].to_numpy() <= 8.0) & (train_df["merchant_risk_score"].to_numpy() <= 21.0),
            c_te & (test_df["velocity_score"].to_numpy() <= 8.0) & (test_df["merchant_risk_score"].to_numpy() <= 21.0),
        ),
        "cand_z6_clean_low_vel_mrk38": (
            c_tr & (train_df["velocity_score"].to_numpy() <= 2.5) & (train_df["merchant_risk_score"].to_numpy() <= 38.0),
            c_te & (test_df["velocity_score"].to_numpy() <= 2.5) & (test_df["merchant_risk_score"].to_numpy() <= 38.0),
        ),
    }

    report: dict[str, dict] = {}
    for name, (m_tr, m_te) in candidates.items():
        n_tr_z = int(m_tr.sum())
        k_tr_z = int(y[m_tr].sum())
        fold_zero = all(int(y[(folds == f) & m_tr].sum()) == 0 for f in range(5))
        ub = wilson_upper_bound(k_tr_z, n_tr_z)
        report[name] = {
            "train_rows": n_tr_z,
            "train_frauds": k_tr_z,
            "test_rows": int(m_te.sum()),
            "all_5_folds_zero": fold_zero,
            "wilson_95_ub": round(ub, 6),
            "approved_for_inversion": bool(k_tr_z == 0 and fold_zero and ub < 0.0005),
        }
    return report


def run_clean_uid_forensics() -> dict:
    t0 = time.time()
    data_dir = resolve_shared_dir(REPO_ROOT, "data")
    scratch_dir = resolve_shared_dir(REPO_ROOT, "scratch")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")
    y = train_df["is_fraud"].to_numpy(dtype=np.float64)
    folds = train_df["fold"].to_numpy(dtype=np.int64)
    n_tr = len(train_df)
    audit_canonical_folds(folds, expected_len=n_tr, min_folds=5)

    # Audit zero-fraud zones
    zone_audit = screen_candidate_zero_fraud_zones(train_df, test_df, y, folds)

    # Evaluate clean fold-isolated UID Newton calibration on v59 Track B (if present)
    base_oof_p = scratch_dir / "oof_v59_track_b_fortress.npy"
    base_te_p = scratch_dir / "test_v59_track_b_fortress.npy"
    uid_report: dict = {"executed": False}
    if base_oof_p.exists() and base_te_p.exists():
        p_oof = np.clip(np.load(base_oof_p).astype(np.float64), 1e-6, 1.0 - 1e-6)
        p_te = np.clip(np.load(base_te_p).astype(np.float64), 1e-6, 1.0 - 1e-6)
        z_oof = logit(p_oof)
        z_te = logit(p_te)
        base_auc = float(roc_auc_score(y, z_oof))

        drop_tr = [c for c in ("id", "is_fraud", "fold") if c in train_df.columns]
        full = pd.concat([train_df.drop(columns=drop_tr), test_df.drop(columns=["id"])], ignore_index=True)
        c_card = pd.factorize(full["card_type"].astype(str))[0].astype(np.int64)
        c_cvv = pd.factorize(full["cvv_retry_count"].to_numpy())[0].astype(np.int64)
        c_age = pd.factorize(full["customer_age"].to_numpy())[0].astype(np.int64)
        c_cag = pd.factorize(full["card_age_months"].to_numpy())[0].astype(np.int64)
        c_bal_mod = (np.rint(full["account_balance_usd"].to_numpy() * 100.0) % 100).astype(np.int64)
        uid_codes, n_cl = build_composite_uid([c_card, c_cvv, c_age, c_cag, c_bal_mod])

        res_tr = y - p_oof
        w_tr = p_oof * (1.0 - p_oof)
        oof_step, te_step = strict_infold_uid_newton_step(
            uid_codes[:n_tr], uid_codes[n_tr:], n_cl, res_tr, w_tr, folds, smooth=30.0
        )

        best_lr, best_auc = 0.0, base_auc
        for lr in (0.02, 0.05, 0.08):
            cand = z_oof + lr * oof_step
            sc = float(roc_auc_score(y, cand))
            folds_ok = sum(
                roc_auc_score(y[folds == f], cand[folds == f])
                >= roc_auc_score(y[folds == f], z_oof[folds == f])
                for f in range(5)
            )
            if sc > best_auc + 1e-7 and folds_ok == 5:
                best_auc, best_lr = sc, lr

        if best_lr > 0.0:
            np.save(scratch_dir / "oof_v59_uid_clean_delta.npy", (best_lr * oof_step).astype(np.float32))
            np.save(scratch_dir / "test_v59_uid_clean_delta.npy", (best_lr * te_step).astype(np.float32))

        uid_report = {
            "executed": True,
            "base_auc": round(base_auc, 6),
            "best_auc": round(best_auc, 6),
            "delta_bps": round((best_auc - base_auc) * 10000.0, 3),
            "accepted_lr": best_lr,
            "n_clusters": int(n_cl),
        }

    out = {
        "worker": "forensics_auditor_v59_clean",
        "shrink_eb": 0.0,
        "transductive_train_test_coupling": False,
        "zone_audit": zone_audit,
        "uid_newton_audit": uid_report,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (REPORTS_DIR / "v59_forensics_audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Clean UID & Zone Forensics complete -> reports/v59_forensics_audit.json")
    return out


if __name__ == "__main__":
    run_clean_uid_forensics()
