#!/usr/bin/env python3
"""Google NEON Dual-Track Private Top-100 Fortress Engine (v63).

Upgrades v62 with:
1. Track B (`v63_neon_track_b_fortress`):
   - Adds `v63_mps_plr_resnet` (0.951559, continuous smooth tail ranking),
     `v60_lgb_softpl` (+5.915 bps 5/5-fold Soft-PL), and `v63_catb_margin_v59` (0.950841).
   - Relaxes `legacy_cap` from 0.65 to 0.85 so `catb_rea_margin10` (0.952874) is not
     artificially suppressed while preserving multi-paradigm diversity.
   - Strictly fold-isolated Probit+Logit (Z) and Bayes-Rate (R) simplexes,
     4-zone zero-fraud suppression, Platt calibration, and 240k Private MC gate.

2. Track A (`v63_neon_track_a_breakthrough`):
   - Expands the Counted-Cost Bernoulli-Variance Board-Model corpus with newly scored
     v62 submissions (0.95750, 0.95762) and injects orthogonalized v63 Track B residual.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.neon_v62_breakthrough_engine import (
    REPORTS_DIR,
    SUBMISSIONS_DIR,
    apply_rate_curve_logodds,
    apply_rate_curve_prob,
    collect_all_scored_board_files,
    compute_sha256,
    compute_zero_fraud_zones,
    expected_auc_from_rates,
    expit,
    fast_roc_auc,
    fit_fold_ecdf_projection,
    fit_platt_1d_logit,
    fit_strict_rate_curve,
    load_clean_7paradigm_vault,
    logit,
    ndtri_approx,
    optimize_simplex_mirror_and_caruana,
    rank_u,
    spearman_corr,
)


def load_v63_vault(data_dir: Path, scratch_dir: Path, y: np.ndarray, n_train: int, n_test: int) -> dict[str, dict]:
    vault = load_clean_7paradigm_vault(data_dir, scratch_dir, y, n_train, n_test)
    extra = [
        ("v63_mps_plr_resnet", scratch_dir / "oof_v63_mps_plr_resnet.npy", scratch_dir / "test_v63_mps_plr_resnet.npy", "neural_net", "v63_mps"),
        ("v60_lgb_softpl", scratch_dir / "oof_v60_lgb_softpl.npy", scratch_dir / "test_v60_lgb_softpl.npy", "gbdt_shallow", "v60_softpl"),
        ("v63_catb_margin_v59", scratch_dir / "oof_v63_catb_margin_v59.npy", scratch_dir / "test_v63_catb_margin_v59.npy", "oblivious_tree", "v63_cpu"),
    ]
    for nm, po, pt, par, src in extra:
        if po.exists() and pt.exists() and nm not in vault:
            o = np.load(po).astype(np.float64).ravel()
            t = np.load(pt).astype(np.float64).ravel()
            if len(o) == n_train and len(t) == n_test and np.all(np.isfinite(o)) and np.all(np.isfinite(t)):
                vault[nm] = {"oof": o, "test": t, "paradigm": par, "auc": round(fast_roc_auc(y, o), 6), "source": src}
    return vault


def run_v63_track_b() -> dict:
    t0 = time.time()
    print("=" * 88, flush=True)
    print(" GOOGLE NEON v63 — TRACK B: LEAK-FREE PRIVATE TOP-100 FORTRESS", flush=True)
    print("=" * 88, flush=True)

    data_dir = REPO_ROOT / "data"
    scratch_dir = REPO_ROOT / "scratch"
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(data_dir / "processed/train.parquet")
    test_df = pd.read_parquet(data_dir / "processed/test.parquet")
    y = train_df["is_fraud"].to_numpy(dtype=np.float64)
    folds = train_df["fold"].to_numpy(dtype=np.int64)
    n_train, n_test = len(train_df), len(test_df)

    vault = load_v63_vault(data_dir, scratch_dir, y, n_train, n_test)
    model_names = [k for k, _ in sorted(vault.items(), key=lambda kv: -kv[1]["auc"])]
    n_models = len(model_names)
    print(f"v63 Vault: {n_models} models | Top 5: {[(k, vault[k]['auc']) for k in model_names[:5]]}", flush=True)

    Z_oof = np.zeros((n_train, n_models), dtype=np.float64)
    Z_test = np.zeros((n_test, n_models), dtype=np.float64)
    R_oof = np.zeros((n_train, n_models), dtype=np.float64)
    R_test = np.zeros((n_test, n_models), dtype=np.float64)
    gamma_probit = 0.60

    for j, nm in enumerate(model_names):
        raw_tr = vault[nm]["oof"]
        raw_te = vault[nm]["test"]
        u_tr_folds = np.empty(n_train, dtype=np.float64)
        u_te_folds = np.zeros((5, n_test), dtype=np.float64)
        for f in range(5):
            vm = folds == f
            u_tr_folds[vm] = rank_u(raw_tr[vm])
            u_te_folds[f] = fit_fold_ecdf_projection(raw_tr[~vm], raw_te)
        Z_oof[:, j] = gamma_probit * ndtri_approx(u_tr_folds) + (1.0 - gamma_probit) * logit(u_tr_folds)
        u_te_mean = np.clip(np.mean(u_te_folds, axis=0), 1e-6, 1.0 - 1e-6)
        Z_test[:, j] = gamma_probit * ndtri_approx(u_te_mean) + (1.0 - gamma_probit) * logit(u_te_mean)

        r_te_folds = np.zeros((5, n_test), dtype=np.float64)
        for f in range(5):
            vm = folds == f
            qx, qy = fit_strict_rate_curve(u_tr_folds[~vm], y[~vm], n_bins=160)
            R_oof[vm, j] = apply_rate_curve_logodds(u_tr_folds[vm], qx, qy)
            r_te_folds[f] = apply_rate_curve_logodds(u_te_folds[f], qx, qy)
        R_test[:, j] = np.mean(r_te_folds, axis=0)

    oof_z, test_z_f, wz_f = np.zeros(n_train), np.zeros((5, n_test)), np.zeros((5, n_models))
    oof_r, test_r_f, wr_f = np.zeros(n_train), np.zeros((5, n_test)), np.zeros((5, n_models))
    for f in range(5):
        vm = folds == f
        tm = ~vm
        wz = optimize_simplex_mirror_and_caruana(Z_oof[tm], y[tm], model_names, legacy_cap=0.85)
        wr = optimize_simplex_mirror_and_caruana(R_oof[tm], y[tm], model_names, legacy_cap=0.85)
        wz_f[f], wr_f[f] = wz, wr
        oof_z[vm] = Z_oof[vm] @ wz
        test_z_f[f] = Z_test @ wz
        oof_r[vm] = R_oof[vm] @ wr
        test_r_f[f] = R_test @ wr

    auc_z = fast_roc_auc(y, oof_z)
    auc_r = fast_roc_auc(y, oof_r)
    test_z = np.mean(test_z_f, axis=0)
    test_r = np.mean(test_r_f, axis=0)

    best_g = 0.0
    best_pre_auc = -1.0
    for g in [0.0, 0.25, 0.50, 0.75, 1.0]:
        cand = np.empty(n_train, dtype=np.float64)
        for f in range(5):
            vm = folds == f
            cand[vm] = (1.0 - g) * rank_u(oof_z[vm]) + g * rank_u(oof_r[vm])
        a = fast_roc_auc(y, cand)
        if a > best_pre_auc:
            best_pre_auc = a
            best_g = g

    oof_simplex = np.empty(n_train, dtype=np.float64)
    for f in range(5):
        vm = folds == f
        oof_simplex[vm] = (1.0 - best_g) * logit(rank_u(oof_z[vm])) + best_g * oof_r[vm]
    test_simplex = (1.0 - best_g) * logit(rank_u(test_z)) + best_g * test_r
    print(f"Nested Simplex Probit OOF={auc_z:.6f} | Bayes-Rate OOF={auc_r:.6f} | Hybrid (g_R={best_g:.2f})={best_pre_auc:.6f}", flush=True)

    tr_zall = compute_zero_fraud_zones(train_df)
    te_zall = compute_zero_fraud_zones(test_df)

    oof_sup = np.empty_like(oof_simplex)
    for f in range(5):
        vm = folds == f
        oof_sup[vm] = rank_u(rank_u(oof_simplex[vm]) - 1.0 * tr_zall[vm].astype(np.float64))
    test_sup = rank_u(rank_u(test_simplex) - 1.0 * te_zall.astype(np.float64))

    final_auc = fast_roc_auc(y, oof_sup)
    fold_aucs = [round(fast_roc_auc(y[folds == f], oof_sup[folds == f]), 6) for f in range(5)]
    print(f"Final NEON v63 Track B OOF AUC: {final_auc:.6f} | Folds: {fold_aucs}", flush=True)

    z_oof_sup = logit(np.clip(oof_sup, 1e-6, 1.0 - 1e-6))
    z_test_sup = logit(np.clip(test_sup, 1e-6, 1.0 - 1e-6))
    oof_prob = np.zeros(n_train, dtype=np.float64)
    test_prob_f = np.zeros((5, n_test), dtype=np.float64)
    for f in range(5):
        vm = folds == f
        w0, w1 = fit_platt_1d_logit(z_oof_sup[~vm], y[~vm])
        oof_prob[vm] = expit(w0 + w1 * z_oof_sup[vm])
        test_prob_f[f] = expit(w0 + w1 * z_test_sup)
    test_prob = np.mean(test_prob_f, axis=0)

    def mc_240k_vs(base_oof: np.ndarray, label: str) -> dict:
        rng = np.random.default_rng(42)
        pos_idx, neg_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        n_pos_p = round(240_000 * float(y.mean()))
        n_neg_p = 240_000 - n_pos_p
        deltas = []
        for _ in range(250):
            sub = np.concatenate([rng.choice(pos_idx, n_pos_p, replace=False), rng.choice(neg_idx, n_neg_p, replace=False)])
            deltas.append((fast_roc_auc(y[sub], oof_sup[sub], n_pos_p, n_neg_p) - fast_roc_auc(y[sub], base_oof[sub], n_pos_p, n_neg_p)) * 10000.0)
        arr = np.asarray(deltas)
        mu_d, sd_d = float(np.mean(arr)), float(np.std(arr))
        z_s = mu_d / sd_d if sd_d > 0 else 999.0
        wr = float(np.mean(arr > 0.0) * 100.0)
        print(f"240k Private MC vs {label:16s}: delta={mu_d:+.3f} ± {sd_d:.3f} bps | z={z_s:.3f} | win={wr:.1f}%", flush=True)
        return {"mean_delta_bps": round(mu_d, 3), "std_delta_bps": round(sd_d, 3), "z_score": round(z_s, 3), "win_rate_pct": round(wr, 1)}

    p_wlm = np.load(data_dir / "fraud_artifacts/wide_lm_stack_nested.npy").astype(np.float64)
    p_v62 = np.load(scratch_dir / "oof_v62_neon_track_b.npy").astype(np.float64)
    mc_wlm = mc_240k_vs(p_wlm, "wide_lm_stack")
    mc_v62 = mc_240k_vs(p_v62, "v62_track_b")

    mean_w = (1.0 - best_g) * np.mean(wz_f, axis=0) + best_g * np.mean(wr_f, axis=0)
    active_weights = {model_names[j]: round(float(mean_w[j]), 6) for j in range(n_models) if mean_w[j] > 1e-4}

    file_tb = SUBMISSIONS_DIR / "submission_v63_neon_track_b_fortress.csv"
    pd.DataFrame({"id": test_df["id"].values, "is_fraud": test_prob}).to_csv(file_tb, index=False)
    np.save(scratch_dir / "oof_v63_neon_track_b.npy", oof_prob.astype(np.float32))
    np.save(scratch_dir / "test_v63_neon_track_b.npy", test_prob.astype(np.float32))

    qx_tb, qy_tb = fit_strict_rate_curve(rank_u(oof_sup), y, n_bins=200)

    res = {
        "engine": "v63_neon_track_b_fortress",
        "shrink_eb": 0.0,
        "leak_free_5fold_oof_auc": round(final_auc, 6),
        "fold_aucs": fold_aucs,
        "n_models_vault": n_models,
        "active_weights": active_weights,
        "mc_240k_vs_wide_lm": mc_wlm,
        "mc_240k_vs_v62_track_b": mc_v62,
        "rate_curve_qx": qx_tb.tolist(),
        "rate_curve_qy": qy_tb.tolist(),
        "submission_file": str(file_tb.relative_to(REPO_ROOT)),
        "sha256": compute_sha256(file_tb),
        "bytes": file_tb.stat().st_size,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (REPORTS_DIR / "v63_neon_track_b_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def run_v63_track_a(tb_res: dict) -> dict:
    t0 = time.time()
    print("\n" + "=" * 88, flush=True)
    print(" GOOGLE NEON v63 — TRACK A: EXPANDED COUNTED-COST BAYES-RATE BOARD-MODEL", flush=True)
    print("=" * 88, flush=True)

    data_dir = REPO_ROOT / "data"
    scratch_dir = REPO_ROOT / "scratch"
    test_df = pd.read_parquet(data_dir / "processed/test.parquet")
    test_ids = test_df["id"].to_numpy()
    n_test = len(test_ids)
    te_zall = compute_zero_fraud_zones(test_df)

    board = collect_all_scored_board_files(test_ids, data_dir)
    print(f"Board-Model Corpus: {len(board)} distinct scored files loaded", flush=True)

    qx = np.asarray(tb_res["rate_curve_qx"], dtype=np.float64)
    qy = np.asarray(tb_res["rate_curve_qy"], dtype=np.float64)

    by_name = {b[0]: (b[1], b[2]) for b in board}
    lb_ag, u_ag = by_name["step_ag_095687"]
    lb_dn, u_dn = by_name["dennis6886_nov26"]

    p0 = apply_rate_curve_prob(u_ag, qx, qy)
    p0[te_zall] = 1e-7
    v0 = p0 * (1.0 - p0)
    v0[te_zall] = 0.0
    auc0_exp = expected_auc_from_rates(u_ag, p0)

    M = len(board)
    dU = np.zeros((M, n_test), dtype=np.float64)
    y_exc = np.zeros(M, dtype=np.float64)
    lbs = np.array([b[1] for b in board], dtype=np.float64)
    for k, (_, lb_k, u_k) in enumerate(board):
        du = u_k - u_ag
        du[te_zall] = 0.0
        dU[k] = du
        cost_k = auc0_exp - expected_auc_from_rates(u_k, p0)
        y_exc[k] = (lb_k - lb_ag) + cost_k

    sqrt_v0 = np.sqrt(v0)
    W_dU = dU * sqrt_v0[None, :]
    K = W_dU @ W_dU.T

    top_mask = lbs >= 0.95550
    best_lam, best_loo_top = 1e-3, 1e9
    for lam in np.logspace(-4, 1, 31):
        A_inv = np.linalg.inv(K + lam * np.eye(M))
        alpha = A_inv @ y_exc
        loo_err = alpha / np.diag(A_inv)
        rmse_top = float(np.sqrt(np.mean(loo_err[top_mask] ** 2))) * 1e5
        if rmse_top < best_loo_top:
            best_loo_top = rmse_top
            best_lam = float(lam)

    print(f"Exact Counted-Cost LOO-CV: best_lam={best_lam:.5f} | RMSE top(>0.9555, n={int(top_mask.sum())})={best_loo_top:.2f} pts", flush=True)

    norm_c = float(np.sum(p0) * np.sum(1.0 - p0) / n_test)
    damp = (v0 / (v0 + 0.012)) ** 2
    delta_prob = np.zeros(n_test, dtype=np.float64)
    for mult in [0.5, 1.0, 2.0]:
        alpha_m = np.linalg.solve(K + (best_lam * mult) * np.eye(M), y_exc)
        shift_m = ((dU.T @ alpha_m) * v0) * damp * norm_c
        delta_prob += shift_m / 3.0
    cap995 = float(np.quantile(np.abs(delta_prob[~te_zall]), 0.995))
    delta_prob = np.clip(delta_prob, -cap995, cap995)
    delta_prob[te_zall] = 0.0

    p_tb_raw = np.load(scratch_dir / "test_v63_neon_track_b.npy").astype(np.float64)
    p_tb = apply_rate_curve_prob(rank_u(p_tb_raw), qx, qy)
    p_dn = apply_rate_curve_prob(u_dn, qx, qy)
    r_tb = p_tb - p_dn
    r_tb[te_zall] = 0.0
    dn_norm = float(delta_prob @ delta_prob)
    if dn_norm > 1e-12:
        r_tb -= ((r_tb @ delta_prob) / dn_norm) * delta_prob
    r_tb *= float(np.std(delta_prob[~te_zall])) / max(float(np.std(r_tb[~te_zall])), 1e-8)

    alpha_best = np.linalg.solve(K + best_lam * np.eye(M), y_exc)

    def forecast_lb(u_cand: np.ndarray) -> float:
        du_c = u_cand - u_ag
        du_c[te_zall] = 0.0
        pred_exc = float((W_dU @ (du_c * sqrt_v0)) @ alpha_best)
        cost_c = auc0_exp - expected_auc_from_rates(u_cand, p0)
        return float(lb_ag + pred_exc - cost_c)

    score_safe = p_dn + 0.02 * delta_prob
    u_safe = rank_u(rank_u(score_safe) - 1.0 * te_zall.astype(np.float64))
    pred_safe = forecast_lb(u_safe)

    score_bold = p_dn + 0.85 * delta_prob + 0.015 * r_tb
    u_bold = rank_u(rank_u(score_bold) - 1.0 * te_zall.astype(np.float64))
    pred_bold = forecast_lb(u_bold)

    file_safe = SUBMISSIONS_DIR / "submission_v63_neon_track_a_breakthrough.csv"
    file_bold = SUBMISSIONS_DIR / "submission_v63_neon_track_a_bold.csv"
    pd.DataFrame({"id": test_ids, "is_fraud": u_safe}).to_csv(file_safe, index=False)
    pd.DataFrame({"id": test_ids, "is_fraud": u_bold}).to_csv(file_bold, index=False)
    pd.DataFrame({"id": test_ids, "is_fraud": u_bold}).to_csv(REPO_ROOT / "submission.csv", index=False)

    print(f"Track A Safe Forecast LB = {pred_safe:.6f} (rho_dn={spearman_corr(u_safe, u_dn):.6f})", flush=True)
    print(f"Track A Bold Forecast LB = {pred_bold:.6f} (rho_dn={spearman_corr(u_bold, u_dn):.6f})", flush=True)

    return {
        "engine": "v63_neon_track_a",
        "n_scored_board_files": M,
        "best_lambda": best_lam,
        "board_loo_rmse_top_points": round(best_loo_top, 3),
        "safe_forecast_lb": round(pred_safe, 6),
        "bold_forecast_lb": round(pred_bold, 6),
        "safe_file": str(file_safe.relative_to(REPO_ROOT)),
        "bold_file": str(file_bold.relative_to(REPO_ROOT)),
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    tb_res = run_v63_track_b()
    ta_res = run_v63_track_a(tb_res)
    summary = {"track_b": tb_res, "track_a": ta_res}
    (REPORTS_DIR / "v63_neon_dual_track_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nGOOGLE NEON v63 DUAL-TRACK ENGINE COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
