#!/usr/bin/env python3
"""Swarm Command & Loop Engineering v53: Leak-Free Dual-Track Top-10 Engine.

Remediates all 5 verified codebase defects from the 2026-11-21 forensic audit:
1. Permanently bans HEB `shrink_eb > 0` validation-target leakage (`loop_v43:71-73`).
2. Enforces the canonical `train.parquet["fold"]` StratifiedKFold spine (fixes `v48:71` RNG mismatch).
3. Replaces un-nested 88-feature coordinate overfitting & negative meta-weights with strictly nested
   outer-fold Platt calibration + non-negative L2-regularized simplex optimization (`w_i >= 0`).
4. Applies train-fit projection parameters to test (eliminates `v48:168-169` test-side drift) and
   verifies `|Spearman(oof) - Spearman(test)| <= 0.005` via `src/guardrails/pipeline_auditor.py`.
5. Dual-space Probit (Phi^-1) + Winsorized Logit blending, Empirical-Bayes soft zero-zone dampening
   on Track B (Private LB Top-10), and Trust-Region OOF Residual Injection onto `v50` (0.95521)
   for Track A (Public LB Top-10).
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


def dual_space_score(x: np.ndarray, probit_weight: float = 0.55) -> np.ndarray:
    """Combine Probit Phi^-1(u) (tames >99th pct FP outliers) with winsorized logit(u)."""
    u = rank_u(x)
    z_probit = ndtri(u)
    u_win = np.clip(u, 1e-5, 1.0 - 1e-5)
    z_logit = np.log(u_win / (1.0 - u_win)) / 1.702  # variance-matched to standard normal
    return probit_weight * z_probit + (1.0 - probit_weight) * z_logit


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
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
    """Fit 1D Platt/temperature calibration strictly on training folds."""
    n = x.size
    Xb = np.column_stack([np.ones(n, dtype=np.float64), x])
    w = np.array([math.log(max(float(y.mean()), 1e-6) / max(1.0 - float(y.mean()), 1e-6)), 1.0], dtype=np.float64)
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
    """Compute synthetic CTGAN generator zero-fraud zone masks (Zones 1-4)."""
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
    alpha_0 = 0.5  # Jeffreys prior pseudo-count for soft Empirical-Bayes log-odds shift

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
            # Bounded soft Empirical-Bayes log-odds dampening (never hard-zeros Track B)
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


def swarm_worker_2_load_orthogonal_vault(data_dir: Path, scratch_dir: Path) -> dict:
    """Worker 2 (@vault): Load canonical leak-free orthogonal OOF+Test pairs across all paradigms."""
    fa_dir = data_dir / "fraud_artifacts"
    oof_bank = data_dir / "ladder_vault" / "oof_bank"
    st_dir = data_dir / "sadam_tabpfn"
    bp_dir = data_dir / "external" / "busyaprime_33_members"

    def _load(p: Path) -> np.ndarray:
        if p.suffix == ".csv":
            df = pd.read_csv(p)
            col = [c for c in df.columns if c != "id"][0]
            return df[col].to_numpy(dtype=np.float64).ravel()
        return np.load(p).astype(np.float64).ravel()

    specs: list[tuple[str, str, Path, Path]] = [
        ("wide_lm_stack", "LM+GBDT-Anchor", fa_dir / "wide_lm_stack_nested.npy", fa_dir / "wide_lm_stack_test.npy"),
        ("catb_rea_margin10", "CatBoost-Obliv", scratch_dir / "oof_catboost_rea_obliv10_margin.npy", scratch_dir / "test_catboost_rea_obliv10_margin.npy"),
        ("bipartite_obliv10", "Bipartite-Obliv", scratch_dir / "oof_bipartite_gb_obliv10.npy", scratch_dir / "test_bipartite_gb_obliv10.npy"),
        ("plr_nn_gbdt10", "Neural-PLR", scratch_dir / "oof_plr_nn_gbdt10.npy", scratch_dir / "test_plr_nn_gbdt10.npy"),
        ("tabnet_gbdt10", "Neural-TabNet", scratch_dir / "oof_tabnet_sparse_gbdt10.npy", scratch_dir / "test_tabnet_sparse_gbdt10.npy"),
        ("cgat_gbdt10", "Graph-CGAT", scratch_dir / "oof_contrastive_gat_gbdt10.npy", scratch_dir / "test_contrastive_gat_gbdt10.npy"),
        ("swap_dae_gbdt", "Neural-DAE", scratch_dir / "oof_swap_dae_gbdt.npy", scratch_dir / "test_swap_dae_gbdt.npy"),
        ("ft_transformer_res", "Neural-FTT", scratch_dir / "oof_ft_transformer_res.npy", scratch_dir / "test_ft_transformer_res.npy"),
        ("rmlp_allcat", "Neural-RealMLP", oof_bank / "oof_realmlp_allcat.npy", oof_bank / "test_realmlp_allcat.npy"),
        ("rmlp_te_s2", "Neural-RealMLP", oof_bank / "oof_realmlp_te_s2.npy", oof_bank / "test_realmlp_te_s2.npy"),
        ("ebm_all_bag", "EBM-GAM", oof_bank / "oof_ebm_all_bag.npy", oof_bank / "test_ebm_all_bag.npy"),
        ("glm_dl_s50", "Spline-GLM", oof_bank / "oof_glm_dl_s50_bag.npy", oof_bank / "test_glm_dl_s50_bag.npy"),
        ("tabpfn_100k", "Foundation-TabPFN", st_dir / "pair_oof_tabpfn_100k.csv", st_dir / "pair_test_tabpfn_100k.csv"),
        ("megayak_lm", "LM-GPT2", data_dir / "megayak_lm" / "lm_oof.npy", data_dir / "megayak_lm" / "lm_test.npy"),
        ("tabm_standalone", "Neural-TabM", bp_dir / "tabm_oof.npy", bp_dir / "tabm_test.npy"),
    ]

    loaded: dict[str, dict] = {}
    for name, family, p_oof, p_te in specs:
        if p_oof.exists() and p_te.exists():
            oof = _load(p_oof)
            te = _load(p_te)
            loaded[name] = {
                "family": family,
                "z_oof": dual_space_score(oof),
                "z_test": dual_space_score(te),
            }
    return loaded


def optimize_non_negative_simplex(Z_tr: np.ndarray, y_tr: np.ndarray, l2_reg: float = 0.05) -> np.ndarray:
    """Fit non-negative simplex weights (w >= 0, sum(w) = 1) minimizing regularized logistic loss."""
    m = Z_tr.shape[1]
    w0 = np.full(m, 1.0 / m, dtype=np.float64)

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = Z_tr @ w
        p = sigmoid(z)
        eps = 1e-7
        ll = -float(np.mean(y_tr * np.log(np.clip(p, eps, 1.0 - eps)) + (1.0 - y_tr) * np.log(np.clip(1.0 - p, eps, 1.0 - eps))))
        reg = 0.5 * l2_reg * float(np.sum((w - w0) ** 2))
        grad = (Z_tr.T @ (p - y_tr)) / len(y_tr) + l2_reg * (w - w0)
        return ll + reg, grad

    res = minimize(
        obj_and_grad,
        w0,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 80, "ftol": 1e-7},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    return w_opt / max(float(w_opt.sum()), 1e-12)


def run_v53_swarm_engine(active_track: str = "both", command_mode: str = "swarm") -> dict:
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

    # Parallel Fan-Out: Worker 1 (@forensics) + Worker 2 (@vault)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_w1 = pool.submit(swarm_worker_1_forensics_zones, train_df, test_df, y, folds)
        f_w2 = pool.submit(swarm_worker_2_load_orthogonal_vault, data_dir, scratch_dir)
        res_w1 = f_w1.result()
        vault = f_w2.result()

    names = list(vault.keys())
    Z_oof = np.column_stack([vault[k]["z_oof"] for k in names])
    Z_test = np.column_stack([vault[k]["z_test"] for k in names])

    # Worker 3 (@stacker): Strictly Nested Outer-Fold Platt Calibration + Non-Negative Simplex Stack
    unique_folds = np.unique(folds)
    oof_tb = np.zeros(len(y), dtype=np.float64)
    test_tb = np.zeros(len(test_df), dtype=np.float64)
    fold_weights = []

    for f in unique_folds:
        tr_m = folds != f
        va_m = folds == f

        # Per-fold Platt calibration fit strictly on tr_m
        Z_tr_cal = np.empty_like(Z_oof[tr_m])
        Z_va_cal = np.empty_like(Z_oof[va_m])
        Z_te_cal = np.empty_like(Z_test)
        for j in range(len(names)):
            b_j, a_j = fit_platt_1d(Z_oof[tr_m, j], y[tr_m].astype(np.float64))
            Z_tr_cal[:, j] = b_j + a_j * Z_oof[tr_m, j]
            Z_va_cal[:, j] = b_j + a_j * Z_oof[va_m, j]
            Z_te_cal[:, j] = b_j + a_j * Z_test[:, j]

        w_f = optimize_non_negative_simplex(Z_tr_cal, y[tr_m].astype(np.float64), l2_reg=0.05)
        fold_weights.append(w_f)
        oof_tb[va_m] = Z_va_cal @ w_f
        test_tb += (Z_te_cal @ w_f) / len(unique_folds)

    mean_w = np.mean(fold_weights, axis=0)
    weight_map = {k: round(float(w), 6) for k, w in zip(names, mean_w, strict=False)}
    audit_non_negative_meta_weights(weight_map)

    # Apply fold-verified soft Empirical-Bayes zero-zone dampening on Track B
    oof_tb_eb = oof_tb + res_w1["eb_shift_tr"]
    test_tb_eb = test_tb + res_w1["eb_shift_te"]

    auc_base_wlm = roc_auc_fast(y, vault["wide_lm_stack"]["z_oof"])
    auc_tb_raw = roc_auc_fast(y, oof_tb)
    auc_tb_eb = roc_auc_fast(y, oof_tb_eb)

    # Guardrail: Verify OOF vs Test rank correlation drift against Wide LM Stack anchor
    rho_oof = spearman_fast(oof_tb_eb, vault["wide_lm_stack"]["z_oof"])
    rho_test = spearman_fast(test_tb_eb, vault["wide_lm_stack"]["z_test"])
    audit_oof_test_drift(rho_oof, rho_test, max_drift=0.005)

    p_tb = np.clip(sigmoid(test_tb_eb), 1e-6, 1.0 - 1e-6)
    audit_prediction_array(p_tb, expected_len=len(test_df))

    # 250-Trial 240k Private LB Monte Carlo Validation vs Wide LM Stack
    rng = np.random.default_rng(20261122)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_priv_pos = int(round(239_987 * y.mean()))
    n_priv_neg = 239_987 - n_priv_pos
    mc_deltas = []
    wlm_z_oof = vault["wide_lm_stack"]["z_oof"]
    for _ in range(250):
        s = np.concatenate([
            rng.choice(pos_idx, size=n_priv_pos, replace=False),
            rng.choice(neg_idx, size=n_priv_neg, replace=False),
        ])
        mc_deltas.append((roc_auc_fast(y[s], oof_tb_eb[s]) - roc_auc_fast(y[s], wlm_z_oof[s])) * 1e4)
    mc_arr = np.asarray(mc_deltas)
    mc_z = float(mc_arr.mean() / (mc_arr.std() + 1e-12))

    # Worker 4 (@verifier): Track A Trust-Region OOF Residual Injection onto v50 (0.95521)
    v50_path = sub_dir / "submission_v50_track_a_frontier_top10_champion.csv"
    v50_p = pd.read_csv(v50_path)["is_fraud"].to_numpy(dtype=np.float64)
    z_v50 = dual_space_score(v50_p, probit_weight=0.55)

    # Train-fit orthogonal residual direction (projected strictly using OOF slope, applied to test!)
    r_oof_raw = oof_tb_eb - wlm_z_oof
    r_test_raw = test_tb_eb - vault["wide_lm_stack"]["z_test"]
    r_mu, r_sd = float(r_oof_raw.mean()), float(r_oof_raw.std()) + 1e-12
    r_test_std = (r_test_raw - r_mu) / r_sd

    alpha_trust = 0.025
    delta_z_a = alpha_trust * r_test_std
    z_ta_raw = z_v50 + delta_z_a

    # Preserve 4-zone suppression cleanly for Track A
    u_ta = rank_u(z_ta_raw)
    p_ta = rank_u(u_ta - 2.0 * res_w1["zall_1_4_te"].astype(np.float64))
    rho_ta_v50 = spearman_fast(p_ta, v50_p)
    sigma_dz_ta = float(np.std(delta_z_a))
    audit_prediction_array(p_ta, expected_len=len(test_df))
    audit_track_a_trust_region(rho_ta_v50, sigma_dz_ta, min_rho=0.9990, max_rho=0.99999, max_sigma_dz=0.04)

    # Save Dual-Track Submissions
    sub_dir.mkdir(parents=True, exist_ok=True)
    out_a = sub_dir / "submission_v53_track_a_public_top10.csv"
    out_b = sub_dir / "submission_v53_track_b_private_top10.csv"
    pd.DataFrame({"id": test_df["id"].values, "is_fraud": np.round(p_ta, 8)}).to_csv(out_a, index=False)
    pd.DataFrame({"id": test_df["id"].values, "is_fraud": np.round(p_tb, 8)}).to_csv(out_b, index=False)

    results = {
        "command_mode": command_mode,
        "active_track": active_track,
        "n_orthogonal_models": len(names),
        "shrink_eb": 0.0,
        "wide_lm_baseline_oof_auc": round(auc_base_wlm, 6),
        "track_b_nested_oof_auc_raw": round(auc_tb_raw, 6),
        "track_b_nested_oof_auc_eb": round(auc_tb_eb, 6),
        "track_b_rho_oof_vs_wlm": round(rho_oof, 6),
        "track_b_rho_test_vs_wlm": round(rho_test, 6),
        "track_b_oof_test_drift": round(abs(rho_oof - rho_test), 6),
        "track_b_mc_240k": {
            "mean_delta_bps": round(float(mc_arr.mean()), 3),
            "std_delta_bps": round(float(mc_arr.std()), 3),
            "z_score": round(mc_z, 3),
            "win_rate_pct": round(float(np.mean(mc_arr > 0) * 100.0), 1),
        },
        "track_b_non_negative_weights": weight_map,
        "track_a_rho_vs_v50": round(rho_ta_v50, 6),
        "track_a_sigma_delta_z": round(sigma_dz_ta, 6),
        "zero_fraud_zone_audit": res_w1["zone_audit"],
        "outputs": {
            "track_a": {"file": str(out_a.relative_to(SHARED_ROOT)), "sha256": hashlib.sha256(out_a.read_bytes()).hexdigest()},
            "track_b": {"file": str(out_b.relative_to(SHARED_ROOT)), "sha256": hashlib.sha256(out_b.read_bytes()).hexdigest()},
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    rep_path = REPO_ROOT / "reports" / "v53_swarm_dual_top10_results.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command", default="swarm", choices=["swarm", "boost", "loop"])
    parser.add_argument("--track", default="both", choices=["both", "track_a", "track_b"])
    args = parser.parse_args()
    run_v53_swarm_engine(active_track=args.track, command_mode=args.command)
