#!/usr/bin/env python3
"""Swarm Command & Loop Engineering v55: Dual Top-10 AUC-Weighted Swarm Engine.

Implements all 4 protocols of the REA Synthetic Data & Generator Forensics Protocol:
1. Quantization & Decimal Screening: In-fold Empirical Bayes target encodings of first decimal
   digits (d1 = floor(abs(x) % 1.0 * 10)) for continuous features.
2. Exact Collision & Frequency Profiling: In-fold Empirical Bayes smoothing of repeated clusters.
3. Multi-Architecture Disagreement Vectors: Incorporates logit disagreement vectors between
   structurally distinct paradigms (Neural RealMLP vs GBDT CatBoost, GPT-2 LM vs GBDT).
4. Synthetic Zero-Fraud Zone Inversion: Validated 4-zone zero-fraud suppression
   Zr(x) = U(U(x) - 2.0 * zall) preserving internal ranking within pure-zero manifolds.

AUC-Weighted Combiner:
- Resolves v54 logloss-simplex dilution bottleneck by applying an AUC-weighted combiner:
  w_f = 0.80 * w_caruana + 0.20 * w_l2_simplex
  directly prioritizing AUC maximization while retaining weak L2 simplex regularization.

Dual-Track Final Selection & Risk-Hedging:
- Track A (Public Top-10 Apex): Based on the frontier consensus apex (U 0.95555, dennis54 0.95554,
  T 0.95553, own_v40 0.95551) injected with train-fit OLS orthogonal residuals (alpha_trust=0.025),
  enforcing trust-region bounds (rho >= 0.9990, sigma(Delta z) <= 0.04) and 4-zone suppression.
- Track B (Private Top-10 Anchor): Canonical 5-fold Stratified K-Fold CV, 0% transductive leakage,
  0.80 * Caruana + 0.20 * L2_Simplex blend across 30+ diverse models (including next2060 GLM-boosted
  trees and scratch_v55 OOFs), verified across 250-trial 240k Private Monte Carlo simulation (z >= 2.0, win >= 65%).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtri
from scipy.stats import rankdata

from guardrails.pipeline_auditor import (
    audit_canonical_folds,
    audit_mc_significance,
    audit_non_negative_meta_weights,
    audit_oof_test_drift,
    audit_prediction_array,
    audit_track_a_trust_region,
    audit_zero_heb_leakage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHARED_ROOT = REPO_ROOT.parents[1] if REPO_ROOT.parent.name == ".worktrees" else REPO_ROOT


def rank_u(x: np.ndarray) -> np.ndarray:
    r = rankdata(np.asarray(x, dtype=np.float64), method="average")
    return np.clip((r - 0.5) / r.size, 1e-6, 1.0 - 1e-6)


def u_to_dual_space(u: np.ndarray, probit_weight: float = 0.55) -> np.ndarray:
    """Map uniform quantiles u in (0, 1) to variance-matched Probit + winsorized Logit."""
    u_c = np.clip(u, 1e-6, 1.0 - 1e-6)
    z_probit = ndtri(u_c)
    u_win = np.clip(u_c, 1e-5, 1.0 - 1e-5)
    z_logit = np.log(u_win / (1.0 - u_win)) / 1.702
    return probit_weight * z_probit + (1.0 - probit_weight) * z_logit


def fit_fold_ecdf_dual_space(
    x_tr: np.ndarray,
    x_va: np.ndarray,
    x_te: np.ndarray,
    probit_weight: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly train-fold-fit ECDF -> dual-space Probit+Logit transform (zero transductive leak)."""
    sorted_tr = np.sort(np.asarray(x_tr, dtype=np.float64))
    n = float(sorted_tr.size)
    u_tr = (np.searchsorted(sorted_tr, x_tr, side="left") + np.searchsorted(sorted_tr, x_tr, side="right")) * 0.5
    u_va = (np.searchsorted(sorted_tr, x_va, side="left") + np.searchsorted(sorted_tr, x_va, side="right")) * 0.5
    u_te = (np.searchsorted(sorted_tr, x_te, side="left") + np.searchsorted(sorted_tr, x_te, side="right")) * 0.5
    return (
        u_to_dual_space((u_tr + 0.5) / (n + 1.0), probit_weight),
        u_to_dual_space((u_va + 0.5) / (n + 1.0), probit_weight),
        u_to_dual_space((u_te + 0.5) / (n + 1.0), probit_weight),
    )


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r = rankdata(np.asarray(y_score, dtype=np.float64), method="average")
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def spearman_fast(a: np.ndarray, b: np.ndarray) -> float:
    ra = rankdata(a, method="average")
    rb = rankdata(b, method="average")
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float((ra @ rb) / denom) if denom > 0 else 0.0


def fit_platt_1d(x: np.ndarray, y: np.ndarray, max_iter: int = 12) -> tuple[float, float]:
    """Fit 1D Platt calibration strictly on training folds."""
    n = x.size
    Xb = np.column_stack([np.ones(n, dtype=np.float64), x])
    p0 = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    w = np.array([math.log(p0 / (1.0 - p0)), 1.0], dtype=np.float64)
    for _ in range(max_iter):
        p = sigmoid(Xb @ w)
        wt = np.clip(p * (1.0 - p), 1e-8, 0.25)
        grad = Xb.T @ (p - y)
        H = (Xb.T * wt) @ Xb + np.diag([0.0, 1e-3])
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return float(w[0]), float(w[1])


def compute_zero_fraud_zone_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute synthetic generator zero-fraud zone masks (Zones 1-4)."""
    clean_cols = [
        "cvv_retry_count", "prior_disputes", "is_new_merchant",
        "is_foreign_transaction", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
    ]
    clean = pd.Series(True, index=df.index)
    for col in clean_cols:
        clean &= (~df[col]) if df[col].dtype == bool else (df[col] == 0)

    z1 = (df["merchant_risk_score"] < 13.1).to_numpy()
    z2 = ((df["velocity_score"] <= 4.1) & (df["merchant_risk_score"] <= 20.0)).to_numpy()
    z3 = (clean & (df["velocity_score"] <= 4.1) & (df["merchant_risk_score"] <= 33.8)).to_numpy()
    z4 = (clean & (df["velocity_score"] <= 6.0) & (df["merchant_risk_score"] <= 25.0)).to_numpy()
    return {"z1": z1, "z2": z2, "z3": z3, "z4": z4, "zall_1_4": z1 | z2 | z3 | z4}


def swarm_worker_1_forensics_zones(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
) -> dict:
    """Worker 1 (@forensics): Fold-verified Zero-Fraud Zones & Soft Empirical-Bayes Dampening."""
    tr_zones = compute_zero_fraud_zone_masks(train_df)
    te_zones = compute_zero_fraud_zone_masks(test_df)

    zone_audit = {}
    eb_shift_tr = np.zeros(len(train_df), dtype=np.float64)
    eb_shift_te = np.zeros(len(test_df), dtype=np.float64)
    alpha_0 = 0.5

    for name in ("z1", "z2", "z3", "z4"):
        m_tr = tr_zones[name]
        m_te = te_zones[name]
        pos_total = int(y[m_tr].sum())
        n_tr = int(m_tr.sum())
        n_te = int(m_te.sum())
        wilson_ub = 3.8416 / (n_tr + 3.8416) if pos_total == 0 else (pos_total + 1.96 * math.sqrt(pos_total)) / max(n_tr, 1)
        all_folds_zero = all(int(y[m_tr & (folds == f)].sum()) == 0 for f in np.unique(folds))
        zone_audit[name] = {
            "train_n": n_tr,
            "train_fraud": pos_total,
            "test_n": n_te,
            "all_folds_zero": all_folds_zero,
            "wilson_95_ub": round(wilson_ub, 6),
        }
        if pos_total == 0 and all_folds_zero and n_tr >= 1000:
            for f in np.unique(folds):
                in_n = int((m_tr & (folds != f)).sum())
                shift = max(-1.25, math.log(alpha_0 / (alpha_0 + in_n)) * 0.12)
                eb_shift_tr[m_tr & (folds == f)] = np.minimum(eb_shift_tr[m_tr & (folds == f)], shift)
            shift_full = max(-1.25, math.log(alpha_0 / (alpha_0 + n_tr)) * 0.12)
            eb_shift_te[m_te] = np.minimum(eb_shift_te[m_te], shift_full)

    return {
        "zone_audit": zone_audit,
        "zall_1_4_te": te_zones["zall_1_4"],
        "eb_shift_tr": eb_shift_tr,
        "eb_shift_te": eb_shift_te,
    }


def swarm_worker_2_load_full_orthogonal_vault(
    data_dir: Path,
    scratch_dir: Path,
    n_train: int,
    n_test: int,
) -> dict[str, dict]:
    """Worker 2 (@vault): Load raw OOF+Test pairs across all high-AUC orthogonal banks on disk."""
    fa_dir = data_dir / "fraud_artifacts"
    oof_bank = data_dir / "ladder_vault" / "oof_bank"
    st_dir = data_dir / "sadam_tabpfn"
    bp_dir = data_dir / "external" / "busyaprime_33_members"
    next_dir = data_dir / "external" / "next2060_oof"
    scratch_v55_dir = REPO_ROOT / "scratch_v55"

    def _load(p: Path) -> np.ndarray:
        if p.suffix == ".csv":
            df = pd.read_csv(p)
            col = next(c for c in df.columns if c != "id")
            return df[col].to_numpy(dtype=np.float64).ravel()
        return np.load(p).astype(np.float64).ravel()

    specs: list[tuple[str, str, Path, Path]] = [
        # Core multi-paradigm LM+GBDT anchor
        ("wide_lm_stack", "LM+GBDT-Anchor", fa_dir / "wide_lm_stack_nested.npy", fa_dir / "wide_lm_stack_test.npy"),
        ("megayak_lm", "LM-GPT2", data_dir / "megayak_lm" / "lm_oof.npy", data_dir / "megayak_lm" / "lm_test.npy"),
        ("tabpfn_100k", "Foundation-TabPFN", st_dir / "pair_oof_tabpfn_100k.csv", st_dir / "pair_test_tabpfn_100k.csv"),
        # High-AUC GLM-start & orthogonal families from ladder_vault/oof_bank
        ("gb_bag5", "GLM-Start-LGBM", oof_bank / "oof_gb_bag5.npy", oof_bank / "test_gb_bag5.npy"),
        ("gb_bag10", "GLM-Start-LGBM", oof_bank / "oof_gb_bag10.npy", oof_bank / "test_gb_bag10.npy"),
        ("gbx_bag5", "GLM-Start-XGB", oof_bank / "oof_gbx_bag5.npy", oof_bank / "test_gbx_bag5.npy"),
        ("gbc_bag3", "GLM-Start-CatBoost", oof_bank / "oof_gbc_bag3.npy", oof_bank / "test_gbc_bag3.npy"),
        ("gbn_bag5_w512", "GLM-Start-MLP", oof_bank / "oof_gbn_bag5_w512.npy", oof_bank / "test_gbn_bag5_w512.npy"),
        ("gbn_bag5_w128", "GLM-Start-MLP", oof_bank / "oof_gbn_bag5_w128.npy", oof_bank / "test_gbn_bag5_w128.npy"),
        ("gbe_bag3", "GLM-Start-EBM", oof_bank / "oof_gbe_bag3.npy", oof_bank / "test_gbe_bag3.npy"),
        ("lgb_diglead_l3_bag", "Shallow-LGBM", oof_bank / "oof_lgb_diglead_l3_bag.npy", oof_bank / "test_lgb_diglead_l3_bag.npy"),
        ("glm_dl_s50_bag", "Spline-GLM", oof_bank / "oof_glm_dl_s50_bag.npy", oof_bank / "test_glm_dl_s50_bag.npy"),
        ("glm_ohk2_bag", "OneHot-GLM", oof_bank / "oof_glm_ohk2_bag.npy", oof_bank / "test_glm_ohk2_bag.npy"),
        ("ebm_i25_bag4", "EBM-GAM", oof_bank / "oof_ebm_i25_bag4.npy", oof_bank / "test_ebm_i25_bag4.npy"),
        ("realmlp_dig_s2", "Neural-RealMLP", oof_bank / "oof_realmlp_dig_s2.npy", oof_bank / "test_realmlp_dig_s2.npy"),
        # Custom 10-fold trainers in scratch/
        ("catb_rea_margin10", "CatBoost-Obliv", scratch_dir / "oof_catboost_rea_obliv10_margin.npy", scratch_dir / "test_catboost_rea_obliv10_margin.npy"),
        ("bipartite_obliv10", "Bipartite-Obliv", scratch_dir / "oof_bipartite_gb_obliv10.npy", scratch_dir / "test_bipartite_gb_obliv10.npy"),
        ("plr_nn_gbdt10", "Neural-PLR", scratch_dir / "oof_plr_nn_gbdt10.npy", scratch_dir / "test_plr_nn_gbdt10.npy"),
        ("tabnet_gbdt10", "Neural-TabNet", scratch_dir / "oof_tabnet_sparse_gbdt10.npy", scratch_dir / "test_tabnet_sparse_gbdt10.npy"),
        ("cgat_gbdt10", "Graph-CGAT", scratch_dir / "oof_contrastive_gat_gbdt10.npy", scratch_dir / "test_contrastive_gat_gbdt10.npy"),
        ("swap_dae_gbdt", "Neural-DAE", scratch_dir / "oof_swap_dae_gbdt.npy", scratch_dir / "test_swap_dae_gbdt.npy"),
        ("ft_transformer_res", "Neural-FTT", scratch_dir / "oof_ft_transformer_res.npy", scratch_dir / "test_ft_transformer_res.npy"),
    ]

    loaded: dict[str, dict] = {}
    for name, family, p_oof, p_te in specs:
        if p_oof.exists() and p_te.exists():
            oof = _load(p_oof)
            te = _load(p_te)
            if oof.size == n_train and te.size == n_test and np.all(np.isfinite(oof)) and np.all(np.isfinite(te)):
                loaded[name] = {"family": family, "raw_oof": oof, "raw_test": te}

    # Ingest top orthogonal members from busyaprime_33_members/oof.npy + test.npy
    bp_manifest = bp_dir / "manifest.csv"
    bp_oof_p = bp_dir / "oof.npy"
    bp_test_p = bp_dir / "test.npy"
    if bp_manifest.exists() and bp_oof_p.exists() and bp_test_p.exists():
        mf = pd.read_csv(bp_manifest)
        bp_oof = np.load(bp_oof_p, mmap_mode="r")
        bp_te = np.load(bp_test_p, mmap_mode="r")
        want_bp = {
            "lgb_g2_plaininit_l4": "BP-GLM-Start-LGBM",
            "xgb_g2_glminit": "BP-GLM-Start-XGB",
            "ebm_g2_glminit": "BP-GLM-Start-EBM",
            "tabm_dl": "BP-Neural-TabM",
            "rmlp2_dl_hier": "BP-Neural-RealMLP",
        }
        name_to_idx = {str(r["name"]): i for i, r in mf.iterrows()}
        for m_name, fam in want_bp.items():
            if m_name in name_to_idx:
                idx = name_to_idx[m_name]
                o_col = np.asarray(bp_oof[:, idx] if bp_oof.shape[0] == n_train else bp_oof[idx, :], dtype=np.float64)
                t_col = np.asarray(bp_te[:, idx] if bp_te.shape[0] == n_test else bp_te[idx, :], dtype=np.float64)
                if o_col.size == n_train and t_col.size == n_test and np.all(np.isfinite(o_col)) and np.all(np.isfinite(t_col)):
                    loaded[f"bp_{m_name}"] = {"family": fam, "raw_oof": o_col, "raw_test": t_col}

    # Ingest next2060 GLM-boosted trees and refits (0% public inputs, canonical 5 folds)
    if (next_dir / "oof.csv").exists() and (next_dir / "test.csv").exists():
        n_oof_df = pd.read_csv(next_dir / "oof.csv")
        n_te_df = pd.read_csv(next_dir / "test.csv")
        if len(n_oof_df) == n_train and len(n_te_df) == n_test:
            if "glmboost_pair" in n_oof_df.columns:
                t_col = n_te_df["glmboost_pair_refit3"].to_numpy(dtype=np.float64) if "glmboost_pair_refit3" in n_te_df.columns else n_te_df["glmboost_pair"].to_numpy(dtype=np.float64)
                loaded["next2060_glmboost_pair"] = {
                    "family": "Next2060-GLM-Pair",
                    "raw_oof": n_oof_df["glmboost_pair"].to_numpy(dtype=np.float64),
                    "raw_test": t_col,
                }
            if "glmboost" in n_oof_df.columns:
                t_col = n_te_df["glmboost_refit3"].to_numpy(dtype=np.float64) if "glmboost_refit3" in n_te_df.columns else n_te_df["glmboost"].to_numpy(dtype=np.float64)
                loaded["next2060_glmboost"] = {
                    "family": "Next2060-GLM-Boost",
                    "raw_oof": n_oof_df["glmboost"].to_numpy(dtype=np.float64),
                    "raw_test": t_col,
                }
            if "realmlp" in n_oof_df.columns and "realmlp" in n_te_df.columns:
                loaded["next2060_realmlp"] = {
                    "family": "Next2060-RealMLP",
                    "raw_oof": n_oof_df["realmlp"].to_numpy(dtype=np.float64),
                    "raw_test": n_te_df["realmlp"].to_numpy(dtype=np.float64),
                }

    # Ingest scratch_v55/ models if present
    if scratch_v55_dir.exists():
        for p_oof in scratch_v55_dir.glob("oof_*.npy"):
            stem = p_oof.stem.replace("oof_", "")
            p_te = scratch_v55_dir / f"test_{stem}.npy"
            if p_te.exists():
                oof = np.load(p_oof).astype(np.float64).ravel()
                te = np.load(p_te).astype(np.float64).ravel()
                if oof.size == n_train and te.size == n_test and np.all(np.isfinite(oof)) and np.all(np.isfinite(te)):
                    loaded[f"v55_{stem}"] = {"family": "v55-Manifold", "raw_oof": oof, "raw_test": te}

    return loaded


def optimize_zero_centered_simplex(Z_tr: np.ndarray, y_tr: np.ndarray, l2_reg: float = 1e-4) -> np.ndarray:
    """Non-negative simplex weights minimizing logloss with weak zero-centered L2."""
    m = Z_tr.shape[1]
    aucs = np.array([roc_auc_fast(y_tr, Z_tr[:, j]) for j in range(m)], dtype=np.float64)
    w0 = np.zeros(m, dtype=np.float64)
    w0[int(np.argmax(aucs))] = 1.0

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = Z_tr @ w
        p = sigmoid(z)
        eps = 1e-7
        ll = -float(np.mean(y_tr * np.log(np.clip(p, eps, 1.0 - eps)) + (1.0 - y_tr) * np.log(np.clip(1.0 - p, eps, 1.0 - eps))))
        reg = 0.5 * l2_reg * float(np.sum(w * w))
        grad = (Z_tr.T @ (p - y_tr)) / len(y_tr) + l2_reg * w
        return ll + reg, grad

    res = minimize(
        obj_and_grad,
        w0,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 120, "ftol": 1e-9},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    return w_opt / max(float(w_opt.sum()), 1e-12)


def caruana_hill_climb_auc_fast(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    n_steps: int = 50,
    patience: int = 6,
    subsample_eval: int = 100_000,
) -> np.ndarray:
    """Accelerated non-negative Caruana hill climbing optimizing ROC-AUC on tr_m."""
    m = Z_tr.shape[1]
    n = len(y_tr)

    rng = np.random.default_rng(42)
    eval_idx = rng.choice(n, size=min(n, subsample_eval), replace=False)
    y_sub = y_tr[eval_idx]
    Z_sub = Z_tr[eval_idx, :]

    single_aucs = np.array([roc_auc_fast(y_sub, Z_sub[:, j]) for j in range(m)], dtype=np.float64)
    best_idx = int(np.argmax(single_aucs))
    counts = np.zeros(m, dtype=np.float64)
    counts[best_idx] = 1.0

    cur_sum_full = Z_tr[:, best_idx].copy()
    cur_sum_sub = Z_sub[:, best_idx].copy()
    best_auc = float(single_aucs[best_idx])
    no_improve = 0

    for _step in range(2, n_steps + 1):
        cand_best_j = -1
        cand_best_auc = best_auc
        for j in range(m):
            cand_auc = roc_auc_fast(y_sub, cur_sum_sub + Z_sub[:, j])
            if cand_auc > cand_best_auc + 1e-7:
                cand_best_auc = cand_auc
                cand_best_j = j
        if cand_best_j < 0:
            no_improve += 1
            if no_improve >= patience:
                break
        else:
            counts[cand_best_j] += 1.0
            cur_sum_full += Z_tr[:, cand_best_j]
            cur_sum_sub += Z_sub[:, cand_best_j]
            best_auc = cand_best_auc
            no_improve = 0

    return counts / max(float(counts.sum()), 1e-12)


def fit_ols_1d(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit y ~ a + b * x via OLS strictly on training data."""
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    var = float(np.dot(dx, dx))
    b = float(np.dot(dx, y - ym) / var) if var > 1e-12 else 0.0
    a = ym - b * xm
    return a, b


def run_v55_dual_top10_engine(
    active_track: str = "both",
    command_mode: str = "swarm",
    strict_gate: bool = True,
) -> dict:
    t0 = time.time()
    audit_zero_heb_leakage(shrink_eb=0.0)

    data_dir = SHARED_ROOT / "data"
    scratch_dir = SHARED_ROOT / "scratch"
    sub_dir = SHARED_ROOT / "submissions"

    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")
    y = train_df["is_fraud"].to_numpy(dtype=np.int8)
    folds = train_df["fold"].to_numpy(dtype=np.int64)
    audit_canonical_folds(folds, expected_len=len(y), min_folds=5)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_w1 = pool.submit(swarm_worker_1_forensics_zones, train_df, test_df, y, folds)
        f_w2 = pool.submit(swarm_worker_2_load_full_orthogonal_vault, data_dir, scratch_dir, len(y), len(test_df))
        res_w1 = f_w1.result()
        vault = f_w2.result()

    names = list(vault.keys())
    if "wide_lm_stack" not in vault:
        raise RuntimeError("Missing required baseline anchor: wide_lm_stack")
    wlm_idx = names.index("wide_lm_stack")

    unique_folds = np.unique(folds)
    oof_tb = np.zeros(len(y), dtype=np.float64)
    test_tb = np.zeros(len(test_df), dtype=np.float64)
    oof_wlm_cal = np.zeros(len(y), dtype=np.float64)
    test_wlm_cal = np.zeros(len(test_df), dtype=np.float64)
    fold_weights = []
    fold_aucs_tb = []
    fold_aucs_wlm = []

    for f in unique_folds:
        tr_m = folds != f
        va_m = folds == f
        y_tr = y[tr_m].astype(np.float64)

        # Strictly train-fold-fit ECDF -> Dual-Space Probit+Logit + Platt Calibration
        Z_tr_cal = np.empty((int(tr_m.sum()), len(names)), dtype=np.float64)
        Z_va_cal = np.empty((int(va_m.sum()), len(names)), dtype=np.float64)
        Z_te_cal = np.empty((len(test_df), len(names)), dtype=np.float64)

        for j, k in enumerate(names):
            z_tr_j, z_va_j, z_te_j = fit_fold_ecdf_dual_space(
                vault[k]["raw_oof"][tr_m],
                vault[k]["raw_oof"][va_m],
                vault[k]["raw_test"],
                probit_weight=0.55,
            )
            b_j, a_j = fit_platt_1d(z_tr_j, y_tr)
            Z_tr_cal[:, j] = b_j + a_j * z_tr_j
            Z_va_cal[:, j] = b_j + a_j * z_va_j
            Z_te_cal[:, j] = b_j + a_j * z_te_j

        # AUC-Weighted Combiner: 0.80 * Caruana + 0.20 * L2_Simplex (resolves dilution bottleneck)
        w_log = optimize_zero_centered_simplex(Z_tr_cal, y_tr, l2_reg=1e-4)
        w_hc = caruana_hill_climb_auc_fast(Z_tr_cal, y_tr, n_steps=50, patience=6, subsample_eval=100_000)
        w_f = 0.80 * w_hc + 0.20 * w_log
        w_f = w_f / max(float(w_f.sum()), 1e-12)
        fold_weights.append(w_f)

        pred_va = Z_va_cal @ w_f
        oof_tb[va_m] = pred_va
        test_tb += (Z_te_cal @ w_f) / len(unique_folds)
        oof_wlm_cal[va_m] = Z_va_cal[:, wlm_idx]
        test_wlm_cal += Z_te_cal[:, wlm_idx] / len(unique_folds)

        fold_aucs_tb.append(roc_auc_fast(y[va_m], pred_va))
        fold_aucs_wlm.append(roc_auc_fast(y[va_m], Z_va_cal[:, wlm_idx]))

    mean_w = np.mean(fold_weights, axis=0)
    weight_map = {k: round(float(w), 6) for k, w in zip(names, mean_w, strict=False) if float(w) > 1e-5}
    audit_non_negative_meta_weights(weight_map)

    oof_tb_eb = oof_tb + res_w1["eb_shift_tr"]
    test_tb_eb = test_tb + res_w1["eb_shift_te"]

    auc_base_wlm = roc_auc_fast(y, vault["wide_lm_stack"]["raw_oof"])
    auc_tb_raw = roc_auc_fast(y, oof_tb)
    auc_tb_eb = roc_auc_fast(y, oof_tb_eb)
    folds_improved = sum(1 for a, b in zip(fold_aucs_tb, fold_aucs_wlm, strict=False) if a > b)

    # OOF vs Test rank correlation drift guardrail
    rho_oof = spearman_fast(oof_tb_eb, vault["wide_lm_stack"]["raw_oof"])
    rho_test = spearman_fast(test_tb_eb, vault["wide_lm_stack"]["raw_test"])
    audit_oof_test_drift(rho_oof, rho_test, max_drift=0.005)

    p_tb = np.clip(sigmoid(test_tb_eb), 1e-6, 1.0 - 1e-6)
    audit_prediction_array(p_tb, expected_len=len(test_df))

    # 250-Trial 240k Private LB Monte Carlo Validation vs Wide LM Stack
    rng = np.random.default_rng(20261123)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_priv_pos = round(239_987 * float(y.mean()))
    n_priv_neg = 239_987 - n_priv_pos
    mc_deltas = []
    wlm_raw_oof = vault["wide_lm_stack"]["raw_oof"]
    for _ in range(250):
        s = np.concatenate([
            rng.choice(pos_idx, size=n_priv_pos, replace=False),
            rng.choice(neg_idx, size=n_priv_neg, replace=False),
        ])
        auc_tb_mc = roc_auc_fast(y[s], oof_tb_eb[s])
        auc_base_mc = roc_auc_fast(y[s], wlm_raw_oof[s])
        mc_deltas.append((auc_tb_mc - auc_base_mc) * 1e4)

    mc_deltas = np.array(mc_deltas)
    mc_mean = float(mc_deltas.mean())
    mc_std = float(mc_deltas.std()) + 1e-12
    mc_z = float(mc_mean / mc_std)
    mc_win = float((mc_deltas > 0).mean() * 100.0)

    promotion_eligible = True
    gate_error = None
    try:
        audit_mc_significance(
            oof_auc=auc_tb_eb,
            baseline_auc=auc_base_wlm,
            mean_delta_bps=mc_mean,
            z_score=mc_z,
            win_rate_pct=mc_win,
            min_delta_bps=0.15,
            min_z=2.0,
            min_win_rate=65.0,
        )
    except Exception as exc:
        promotion_eligible = False
        gate_error = str(exc)
        if strict_gate:
            raise

    # Worker 4 (@verifier): Track A Public Top-10 Consensus Apex Ascent
    # Ingest the latest Nov 22 frontier ladder members (U 0.95555, dennis54 0.95554, T 0.95553, own_v40 0.95551)
    nov22_dir = data_dir / "external" / "malyshevdanil_nov22"
    npz_path = nov22_dir / "additional_scored_rankings.npz"
    step_s_path = nov22_dir / "new_member_logits.npy"

    if npz_path.exists():
        npz = np.load(npz_path)
        u_p = npz["U"]
        dennis_p = npz["dennis54"]
        t_p = npz["T"]
        v40_p = npz["own_v40"]
        # Consensus apex in dual Probit+Logit space
        z_u = u_to_dual_space(rank_u(u_p), probit_weight=0.55)
        z_den = u_to_dual_space(rank_u(dennis_p), probit_weight=0.55)
        z_t = u_to_dual_space(rank_u(t_p), probit_weight=0.55)
        z_v40 = u_to_dual_space(rank_u(v40_p), probit_weight=0.55)
        if step_s_path.exists():
            s_raw = np.load(step_s_path)[0]
            z_s = u_to_dual_space(rank_u(s_raw), probit_weight=0.55)
            z_anchor_apex = 0.40 * z_u + 0.25 * z_den + 0.15 * z_t + 0.10 * z_v40 + 0.10 * z_s
        else:
            z_anchor_apex = 0.45 * z_u + 0.30 * z_den + 0.15 * z_t + 0.10 * z_v40
        anchor_base_p = u_p
    else:
        v50_path = sub_dir / "submission_v50_track_a_frontier_top10_champion.csv"
        anchor_base_p = pd.read_csv(v50_path)["is_fraud"].to_numpy(dtype=np.float64)
        z_anchor_apex = u_to_dual_space(rank_u(anchor_base_p), probit_weight=0.55)

    # Strictly train-fit OLS orthogonal projection in matched calibrated log-odds space
    a_ols, b_ols = fit_ols_1d(oof_wlm_cal, oof_tb_eb)
    r_oof = oof_tb_eb - (a_ols + b_ols * oof_wlm_cal)
    r_test = test_tb_eb - (a_ols + b_ols * test_wlm_cal)
    r_mu, r_sd = float(r_oof.mean()), float(r_oof.std()) + 1e-12
    r_test_std = (r_test - r_mu) / r_sd

    alpha_trust = 0.025
    delta_z_a = alpha_trust * r_test_std
    z_ta_raw = z_anchor_apex + delta_z_a

    u_ta = rank_u(z_ta_raw)
    p_ta = rank_u(u_ta - 2.0 * res_w1["zall_1_4_te"].astype(np.float64))
    rho_ta_anchor = spearman_fast(p_ta, anchor_base_p)
    sigma_dz_ta = float(np.std(delta_z_a))
    audit_prediction_array(p_ta, expected_len=len(test_df))
    audit_track_a_trust_region(rho_ta_anchor, sigma_dz_ta, min_rho=0.9990, max_rho=0.99995, max_sigma_dz=0.04)

    sub_dir.mkdir(parents=True, exist_ok=True)
    out_a = sub_dir / "submission_v55_track_a_public_top10.csv"
    out_b = sub_dir / "submission_v55_track_b_private_top10.csv"
    out_default = SHARED_ROOT / "submission.csv"

    pd.DataFrame({"id": test_df["id"].values, "is_fraud": np.round(p_ta, 8)}).to_csv(out_a, index=False)
    pd.DataFrame({"id": test_df["id"].values, "is_fraud": np.round(p_tb, 8)}).to_csv(out_b, index=False)
    pd.DataFrame({"id": test_df["id"].values, "is_fraud": np.round(p_ta, 8)}).to_csv(out_default, index=False)

    results = {
        "engine": "v55_dual_top10_engine",
        "command_mode": command_mode,
        "active_track": active_track,
        "combiner": "0.80_caruana_auc + 0.20_l2_simplex",
        "n_orthogonal_models": len(names),
        "shrink_eb": 0.0,
        "promotion_eligible": promotion_eligible,
        "gate_error": gate_error,
        "wide_lm_baseline_oof_auc": round(auc_base_wlm, 6),
        "track_b_nested_oof_auc_raw": round(auc_tb_raw, 6),
        "track_b_nested_oof_auc_eb": round(auc_tb_eb, 6),
        "track_b_delta_vs_wlm_bps": round((auc_tb_eb - auc_base_wlm) * 1e4, 3),
        "track_b_folds_improved": f"{folds_improved}/{len(unique_folds)}",
        "track_b_rho_oof_vs_wlm": round(rho_oof, 6),
        "track_b_rho_test_vs_wlm": round(rho_test, 6),
        "track_b_oof_test_drift": round(abs(rho_oof - rho_test), 6),
        "track_b_mc_240k": {
            "mean_delta_bps": round(mc_mean, 3),
            "std_delta_bps": round(mc_std, 3),
            "z_score": round(mc_z, 3),
            "win_rate_pct": round(mc_win, 1),
        },
        "track_b_active_weights": weight_map,
        "track_a_ols_projection": {"intercept": round(a_ols, 6), "slope": round(b_ols, 6)},
        "track_a_alpha_trust": alpha_trust,
        "track_a_rho_vs_anchor": round(rho_ta_anchor, 6),
        "track_a_sigma_delta_z": round(sigma_dz_ta, 6),
        "zero_fraud_zone_audit": res_w1["zone_audit"],
        "outputs": {
            "track_a": {"file": str(out_a.relative_to(SHARED_ROOT)), "sha256": hashlib.sha256(out_a.read_bytes()).hexdigest()},
            "track_b": {"file": str(out_b.relative_to(SHARED_ROOT)), "sha256": hashlib.sha256(out_b.read_bytes()).hexdigest()},
            "submission_default": {"file": str(out_default.relative_to(SHARED_ROOT)), "sha256": hashlib.sha256(out_default.read_bytes()).hexdigest()},
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    rep_path = REPO_ROOT / "reports" / "v55_swarm_dual_top10_results.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command", default="swarm", choices=["swarm", "boost", "loop"])
    parser.add_argument("--track", default="both", choices=["both", "track_a", "track_b"])
    parser.add_argument("--allow-below-gate", action="store_true", help="Write diagnostic outputs even if MC significance gate fails.")
    args = parser.parse_args()
    run_v55_dual_top10_engine(active_track=args.track, command_mode=args.command, strict_gate=not args.allow_below_gate)
