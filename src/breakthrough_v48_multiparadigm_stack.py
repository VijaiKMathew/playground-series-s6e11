#!/usr/bin/env python3
"""Phase 4 & 5: Parsimonious Multi-Paradigm Rank-Logit Residual Stack & Dual-Track Risk Hedging (v48).

Uses strictly nested 5-fold out-of-fold validation on the highest-orthogonality
cross-paradigm signals (TabM Foundation Model rho=0.8795, EBM/GAM, RealMLP, and
Regularized GLM) to break the 0.953099 strictly leak-free CV plateau while keeping
Track A correlation-constrained on the 0.95487 Public LB frontier.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SHARED_ROOT = REPO_ROOT.parents[1] if REPO_ROOT.parent.name == ".worktrees" else REPO_ROOT


def rankdata_avg(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sx = x[order]
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = sx[1:] != sx[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_ranks = 0.5 * (starts + 1 + ends)
    counts = ends - starts
    ranks[order] = np.repeat(avg_ranks, counts)
    return ranks


def rank_logit(p: np.ndarray) -> np.ndarray:
    """Transform predictions into rank-normalized logit space: z = logit((rank(p) - 0.5) / N)."""
    r = rankdata_avg(p)
    u = np.clip((r - 0.5) / r.size, 1e-7, 1.0 - 1e-7)
    return np.log(u / (1.0 - u))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    r = rankdata_avg(y_score)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def log_loss_fast(y_true: np.ndarray, p: np.ndarray) -> float:
    p_c = np.clip(p, 1e-7, 1.0 - 1e-7)
    y = y_true.astype(np.float64)
    return float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = rankdata_avg(a)
    rb = rankdata_avg(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.linalg.norm(ra) * np.linalg.norm(rb)
    return float((ra @ rb) / denom) if denom > 0 else 0.0


def stratified_kfold_indices(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), dtype=np.int32)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        for k, part in enumerate(np.array_split(idx, n_splits)):
            folds[part] = k
    return folds


def fit_1d_logistic_irls(x: np.ndarray, y: np.ndarray, max_iter: int = 12) -> tuple[float, float]:
    n = x.size
    Xb = np.column_stack([np.ones(n, dtype=np.float64), x])
    w = np.array([np.log(y.mean() / (1.0 - y.mean())), 1.0], dtype=np.float64)
    for _ in range(max_iter):
        p = sigmoid(Xb @ w)
        wt = np.clip(p * (1.0 - p), 1e-8, 0.25)
        grad = Xb.T @ (p - y)
        H = (Xb.T * wt) @ Xb + np.diag([0.0, 1e-4])
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return float(w[0]), float(w[1])


def orthogonalize(vec: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    a = anchor - anchor.mean()
    v = vec - vec.mean()
    proj = (v @ a) / (a @ a + 1e-12)
    orth = v - proj * a
    std = float(orth.std())
    return orth / std if std > 1e-12 else np.zeros_like(orth)


def load_csv_pred(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    col = [c for c in df.columns if c != "id"][0]
    return df[col].to_numpy(dtype=np.float64)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    print("=" * 78)
    print("PHASE 4: PARSIMONIOUS MULTI-PARADIGM NESTED 5-FOLD OOF BREAKTHROUGH (v48)")
    print("=" * 78)

    train_df = pd.read_csv(SHARED_ROOT / "data/competition/train.csv", usecols=["id", "is_fraud"])
    sample_sub = pd.read_csv(SHARED_ROOT / "data/competition/sample_submission.csv")
    y = train_df["is_fraud"].to_numpy(dtype=np.int8)
    n_train = len(y)
    n_test = len(sample_sub)
    folds = stratified_kfold_indices(y, n_splits=5, seed=42)

    # Native log-odds anchor (preserves sharp fraud-tail curvature: OOF AUC = 0.953099)
    anchor_oof = np.load(SHARED_ROOT / "scratch/loop_v46_leakfree_logodds_oof.npy").astype(np.float64).ravel()
    anchor_test = np.load(SHARED_ROOT / "scratch/loop_v46_leakfree_logodds_test.npy").astype(np.float64).ravel()
    a_mean, a_std = float(anchor_oof.mean()), float(anchor_oof.std())
    anchor_oof_s = (anchor_oof - a_mean) / a_std
    anchor_test_s = (anchor_test - a_mean) / a_std
    anchor_auc = roc_auc_fast(y, anchor_oof_s)
    print(f"Baseline Leak-Free Anchor (loop_v46_leakfree_logodds) OOF AUC: {anchor_auc:.6f}")

    # Parsimonious high-orthogonality cross-paradigm candidates (TabM + EBM + RealMLP + GLM)
    bp_dir = SHARED_ROOT / "data/external/busyaprime_33_members"
    manifest = pd.read_csv(bp_dir / "manifest.csv")
    bp_oof = np.load(bp_dir / "oof.npy", mmap_mode="r")
    bp_test = np.load(bp_dir / "test.npy", mmap_mode="r")
    fa_dir = SHARED_ROOT / "data/fraud_artifacts"

    candidates = {
        "tabm_standalone": (
            "Neural-TabM",
            np.load(bp_dir / "tabm_oof.npy").astype(np.float64).ravel(),
            np.load(bp_dir / "tabm_test.npy").astype(np.float64).ravel(),
        ),
        "bp_ebm_g2_glminit": (
            "EBM-GAM",
            bp_oof[:, manifest.index[manifest["name"] == "ebm_g2_glminit"][0]].astype(np.float64),
            bp_test[:, manifest.index[manifest["name"] == "ebm_g2_glminit"][0]].astype(np.float64),
        ),
        "bp_glm_plain_g2_s50": (
            "GLM-Linear",
            bp_oof[:, manifest.index[manifest["name"] == "glm_plain_g2_s50"][0]].astype(np.float64),
            bp_test[:, manifest.index[manifest["name"] == "glm_plain_g2_s50"][0]].astype(np.float64),
        ),
        "fa_realmlp_v1": (
            "Neural-RealMLP",
            np.load(fa_dir / "realmlp_v1_oof.npy").astype(np.float64).ravel(),
            np.load(fa_dir / "realmlp_v1_test.npy").astype(np.float64).ravel(),
        ),
    }

    cnames = list(candidates.keys())
    R_oof = np.empty((n_train, len(cnames)), dtype=np.float64)
    R_test = np.empty((n_test, len(cnames)), dtype=np.float64)
    model_summary = []
    for j, name in enumerate(cnames):
        fam, oof, test = candidates[name]
        zo = rank_logit(oof)
        zt = rank_logit(test)
        R_oof[:, j] = orthogonalize(zo, anchor_oof_s)
        R_test[:, j] = orthogonalize(zt, anchor_test_s)
        auc = roc_auc_fast(y, zo)
        rho = spearman_corr(anchor_oof_s, zo)
        model_summary.append({"name": name, "family": fam, "oof_auc": round(auc, 6), "rho_vs_anchor": round(rho, 6)})
        print(f"  Candidate {name:24s} ({fam:15s}) | OOF AUC = {auc:.6f} | rho_vs_anchor = {rho:.5f}")

    # Strictly Nested 5-Fold Out-of-Fold Coordinate Ascent (with shrinkage factor 0.85 to prevent overfit)
    step_grid = [-0.014, -0.010, -0.006, -0.003, 0.003, 0.006, 0.010, 0.014, 0.018, 0.022]
    oof_nested = np.zeros(n_train, dtype=np.float64)
    test_nested = np.zeros(n_test, dtype=np.float64)
    fold_weights = np.zeros((5, len(cnames)), dtype=np.float64)

    for k in range(5):
        tr = folds != k
        va = folds == k
        y_tr = y[tr]
        cur_tr = anchor_oof_s[tr].copy()
        cur_va = anchor_oof_s[va].copy()
        cur_te = anchor_test_s.copy()
        cur_auc = roc_auc_fast(y_tr, cur_tr)
        w_k = np.zeros(len(cnames), dtype=np.float64)

        for j in range(len(cnames)):
            r_tr = R_oof[tr, j]
            best_step = 0.0
            best_auc = cur_auc
            for step in step_grid:
                a = roc_auc_fast(y_tr, cur_tr + step * r_tr)
                if a > best_auc + 2.0e-6:
                    best_auc = a
                    best_step = step
            if best_step != 0.0:
                shrunk = 0.85 * best_step
                cur_tr += shrunk * r_tr
                cur_va += shrunk * R_oof[va, j]
                cur_te += shrunk * R_test[:, j]
                cur_auc = roc_auc_fast(y_tr, cur_tr)
                w_k[j] = shrunk

        oof_nested[va] = cur_va
        test_nested += cur_te / 5.0
        fold_weights[k] = w_k
        va_base = roc_auc_fast(y[va], anchor_oof_s[va])
        va_new = roc_auc_fast(y[va], cur_va)
        print(f"  Fold {k}: Base = {va_base:.6f} -> Nested v48 = {va_new:.6f} (delta = {(va_new - va_base)*1e4:+.2f} bps)")

    nested_oof_auc = roc_auc_fast(y, oof_nested)
    mean_weights = fold_weights.mean(axis=0)
    rho_tb_anchor = spearman_corr(oof_nested, anchor_oof_s)

    print("\n" + "=" * 78)
    print("TRACK B (STRICTLY LEAK-FREE NESTED 5-FOLD MULTI-PARADIGM BREAKTHROUGH):")
    print(f"  Baseline v46 Leak-Free OOF AUC: {anchor_auc:.6f}")
    print(f"  New v48 Multi-Paradigm OOF AUC: {nested_oof_auc:.6f} (DELTA = {(nested_oof_auc - anchor_auc)*1e4:+.2f} bps)")
    print(f"  OOF Spearman rho vs v46 Anchor: {rho_tb_anchor:.6f}")
    print("=" * 78)

    w_pairs = sorted(zip(cnames, mean_weights, strict=False), key=lambda t: abs(t[1]), reverse=True)
    for name, wv in w_pairs:
        print(f"  {name:24s} ({candidates[name][0]:15s}): mean_w = {wv:+.5f}")

    # Calibrate Track B to exact probabilities via 1D IRLS
    b_cal, w_cal = fit_1d_logistic_irls(oof_nested, y.astype(np.float64))
    track_b_oof_prob = np.clip(sigmoid(b_cal + w_cal * oof_nested), 1e-6, 1.0 - 1e-6)
    track_b_test_prob = np.clip(sigmoid(b_cal + w_cal * test_nested), 1e-6, 1.0 - 1e-6)
    tb_ll = log_loss_fast(y, track_b_oof_prob)
    print(f"Track B Calibrated OOF LogLoss: {tb_ll:.5f} | Test range: [{track_b_test_prob.min():.6f}, {track_b_test_prob.max():.6f}]")

    fold_aucs_tb = [round(roc_auc_fast(y[folds == k], oof_nested[folds == k]), 6) for k in range(5)]
    fold_aucs_v46 = [round(roc_auc_fast(y[folds == k], anchor_oof_s[folds == k]), 6) for k in range(5)]

    # 200-Trial Stratified 240,000-Row Private LB Monte Carlo Validation (Track B v48 vs v46 Anchor)
    rng = np.random.default_rng(20261119)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_priv = 239_987
    n_priv_pos = int(round(n_priv * y.mean()))
    n_priv_neg = n_priv - n_priv_pos
    deltas_bps = []
    for _ in range(200):
        sp = rng.choice(pos_idx, size=n_priv_pos, replace=False)
        sn = rng.choice(neg_idx, size=n_priv_neg, replace=False)
        s = np.concatenate([sp, sn])
        deltas_bps.append((roc_auc_fast(y[s], oof_nested[s]) - roc_auc_fast(y[s], anchor_oof_s[s])) * 1e4)
    deltas_bps = np.asarray(deltas_bps)
    mc_win_rate = float(np.mean(deltas_bps > 0) * 100.0)
    print("\n200-Trial 240k Private LB Monte Carlo (Track B v48 vs v46 Leak-Free Anchor):")
    print(f"  Mean Delta: {deltas_bps.mean():+.3f} ± {deltas_bps.std():.3f} bps | Win Rate: {mc_win_rate:.1f}% | Min: {deltas_bps.min():+.3f} bps | Max: {deltas_bps.max():+.3f} bps")

    # =========================================================================
    # PHASE 5: DUAL-TRACK RISK HEDGING (TRACK A OFFENSIVE + TRACK B DEFENSIVE)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 5: DUAL-TRACK RISK HEDGING & CORRELATION-CONSTRAINED FRONTIER")
    print("=" * 78)

    champ_v4_p = load_csv_pred(SHARED_ROOT / "submissions/submission_frontier_v4_board_095487.csv")
    step_f_p = load_csv_pred(SHARED_ROOT / "submissions/submission_frontier_step_f_095489.csv")
    rmlp_ptk_p = load_csv_pred(SHARED_ROOT / "data/external/asteriospanoras_board_files/yekenot_realmlp_pytabkit_v15_submission.csv")
    rmlp_pth_p = load_csv_pred(SHARED_ROOT / "data/external/asteriospanoras_board_files/yekenot_realmlp_pytorch_v28_submission.csv")
    tabm_pub_p = load_csv_pred(SHARED_ROOT / "data/external/asteriospanoras_board_files/busyaprime_v_tabm_submission.csv")

    z_champ = rank_logit(champ_v4_p)
    z_stepf = rank_logit(step_f_p)
    z_tb = rank_logit(track_b_test_prob)
    z_v46 = rank_logit(anchor_test_s)
    z_rmlp_diff = rank_logit(rmlp_ptk_p) - rank_logit(rmlp_pth_p)
    z_tabm_pub = rank_logit(tabm_pub_p)

    # Orthogonalized multi-paradigm frontier vectors against z_champ
    v_cv_lift = orthogonalize(z_tb - z_v46, z_champ)
    v_tb_pull = orthogonalize(z_tb, z_champ)
    v_neural_rep = orthogonalize(z_rmlp_diff, z_champ)
    v_stepf = orthogonalize(z_stepf, z_champ)
    v_tabm = orthogonalize(z_tabm_pub, z_champ)

    # Trust-region step: rho >= 0.9998 vs 0.95487, sigma(Delta z) <= 0.035
    delta_z = (
        0.022 * v_stepf
        + 0.015 * v_cv_lift
        + 0.008 * v_tb_pull
        + 0.008 * v_neural_rep
        + 0.006 * v_tabm
    )
    z_track_a = z_champ + delta_z

    order_a = np.argsort(z_track_a, kind="mergesort")
    sorted_ref = np.sort(champ_v4_p)
    track_a_prob = np.empty_like(champ_v4_p)
    track_a_prob[order_a] = sorted_ref

    rho_a_champ = spearman_corr(track_a_prob, champ_v4_p)
    rho_a_stepf = spearman_corr(track_a_prob, step_f_p)
    rho_a_tb = spearman_corr(track_a_prob, track_b_test_prob)
    rho_tb_champ = spearman_corr(track_b_test_prob, champ_v4_p)
    sigma_dz = float(delta_z.std())

    print(f"Track A vs Champ v4 (0.95487): Spearman rho = {rho_a_champ:.6f} | sigma(Delta z) = {sigma_dz:.5f}")
    print(f"Track A vs Step-F (0.95489):   Spearman rho = {rho_a_stepf:.6f}")
    print(f"Track A vs Track B (v48 CV):   Spearman rho = {rho_a_tb:.6f}")
    print(f"Track B vs Champ v4 (0.95487): Spearman rho = {rho_tb_champ:.6f}")

    sub_dir = REPO_ROOT / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)
    track_a_path = sub_dir / "submission_v48_track_a_frontier_multiparadigm.csv"
    track_b_path = sub_dir / "submission_v48_track_b_multiparadigm_honest_cv.csv"
    root_sub_path = REPO_ROOT / "submission.csv"

    df_a = pd.DataFrame({"id": sample_sub["id"], "is_fraud": np.round(track_a_prob, 8)})
    df_b = pd.DataFrame({"id": sample_sub["id"], "is_fraud": np.round(track_b_test_prob, 8)})
    df_a.to_csv(track_a_path, index=False)
    df_b.to_csv(track_b_path, index=False)
    df_a.to_csv(root_sub_path, index=False)

    # Also mirror to shared submissions/ so both worktree and main stay synchronized
    shared_sub_dir = SHARED_ROOT / "submissions"
    df_a.to_csv(shared_sub_dir / track_a_path.name, index=False)
    df_b.to_csv(shared_sub_dir / track_b_path.name, index=False)

    np.save(SHARED_ROOT / "scratch/v48_track_b_multiparadigm_oof.npy", track_b_oof_prob.astype(np.float32))
    np.save(SHARED_ROOT / "scratch/v48_track_b_multiparadigm_test.npy", track_b_test_prob.astype(np.float32))
    np.save(SHARED_ROOT / "scratch/v48_track_a_frontier_test.npy", track_a_prob.astype(np.float32))

    results = {
        "n_models_stacked": len(cnames) + 1,
        "paradigms": sorted(list({"GBDT-Sovereign"} | {candidates[m][0] for m in cnames})),
        "model_summary": model_summary,
        "baseline_v46_leakfree_oof_auc": round(anchor_auc, 6),
        "track_b_leakfree_5fold_oof_auc": round(nested_oof_auc, 6),
        "track_b_delta_bps_vs_v46": round((nested_oof_auc - anchor_auc) * 1e4, 3),
        "track_b_fold_aucs": fold_aucs_tb,
        "v46_fold_aucs": fold_aucs_v46,
        "track_b_oof_logloss": round(tb_ll, 6),
        "track_b_oof_rho_vs_v46": round(rho_tb_anchor, 6),
        "monte_carlo_200_trials_240k": {
            "mean_delta_bps": round(float(deltas_bps.mean()), 3),
            "std_delta_bps": round(float(deltas_bps.std()), 3),
            "win_rate_pct": round(mc_win_rate, 2),
            "min_delta_bps": round(float(deltas_bps.min()), 3),
            "max_delta_bps": round(float(deltas_bps.max()), 3),
        },
        "learned_ortho_weights": {k: round(float(v), 6) for k, v in w_pairs},
        "track_a": {
            "file": "submissions/submission_v48_track_a_frontier_multiparadigm.csv",
            "bytes": track_a_path.stat().st_size,
            "sha256": sha256_file(track_a_path),
            "spearman_vs_champ_v4_095487": round(rho_a_champ, 6),
            "spearman_vs_step_f_095489": round(rho_a_stepf, 6),
            "spearman_vs_track_b_v48": round(rho_a_tb, 6),
            "sigma_delta_z": round(sigma_dz, 6),
        },
        "track_b": {
            "file": "submissions/submission_v48_track_b_multiparadigm_honest_cv.csv",
            "bytes": track_b_path.stat().st_size,
            "sha256": sha256_file(track_b_path),
            "spearman_vs_champ_v4_095487": round(rho_tb_champ, 6),
        },
    }

    out_json = REPO_ROOT / "reports" / "breakthrough_v48_multiparadigm_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Track A: {track_a_path} (sha256={results['track_a']['sha256'][:12]}...)")
    print(f"Saved Track B: {track_b_path} (sha256={results['track_b']['sha256'][:12]}...)")
    print(f"Saved Results: {out_json}")


if __name__ == "__main__":
    main()
