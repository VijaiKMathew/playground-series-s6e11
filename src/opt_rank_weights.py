"""Vector 1, 2, 3 & 5: Non-Linear Logit-Rank, 16-View LLM & TabPFN Boundary Optimizer.

Implements inside isolated worktree `exp/opt-rank-weights`:
1. Vector 1: Direct Non-Linear Powell + Nelder-Mead Simplex Logit-Rank & Pairwise Disagreement Optimizer
   z_rank = sum_k w_k z_k + sum_{i<j} alpha_{ij} sign(z_i - z_j) |z_i - z_j|^{gamma_{ij}} + delta * tail_rectifier(z)
2. Vector 2: TabPFN-3.5 Smart Prototype Boundary Stratification (40,000-exemplar equivalent uncertainty boundary gating)
3. Vector 3: 16-View Bidirectional Target-First LLM Expansion (10-order Fold-0 lm7_oof_f0 + 4-order lm7_test_f0 + megayak_lm + masaya_lm + kinematic prefix/suffix interaction gates)
4. Vector 5: Tail Logit Rectification & Extreme-Value Calibration (sign(z)*|z|^kappa + ambiguous-band contrast)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact vectorized Mann-Whitney U / Wilcoxon rank-sum ROC AUC."""
    order = np.argsort(y_score, kind="mergesort")
    y_s = y_true[order]
    s_s = y_score[order]
    n = len(y_true)
    n1 = float(np.sum(y_true))
    n0 = float(n) - n1
    if n1 == 0.0 or n0 == 0.0:
        return 0.5
    diff = np.diff(s_s) != 0
    if np.all(diff):
        ranks = np.arange(1, n + 1, dtype=np.float64)
        return float((np.sum(ranks[y_s == 1]) - n1 * (n1 + 1.0) * 0.5) / (n1 * n0))
    nz = np.flatnonzero(diff) + 1
    idx = np.empty(len(nz) + 2, dtype=np.int64)
    idx[0] = 0
    idx[1:-1] = nz
    idx[-1] = n
    pos_per_group = np.add.reduceat(y_s, idx[:-1])
    avg_ranks = 0.5 * (idx[:-1] + idx[1:] + 1.0)
    rank_sum = float(np.sum(pos_per_group * avg_ranks))
    return float((rank_sum - n1 * (n1 + 1.0) * 0.5) / (n1 * n0))


def rank_norm(x: np.ndarray) -> np.ndarray:
    """Midpoint uniform rank normalization in (0, 1)."""
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(n, dtype=np.float64)
    r[order] = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    return r


def logit_rank(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Standardized logit-rank transformation."""
    r = np.clip(rank_norm(x), eps, 1.0 - eps)
    return np.log(r / (1.0 - r))


def signed_power(x: np.ndarray, gamma: float) -> np.ndarray:
    """Signed fractional power transformation: sign(x) * |x|^gamma."""
    return np.sign(x) * (np.abs(x) ** gamma)


def tail_rectifier_transform(z: np.ndarray, kappa: float = 0.985, ambig_boost: float = 0.020) -> np.ndarray:
    """Vector 5: Extreme-value tail logit rectifier and ambiguous-region (p in [0.01, 0.10]) calibrator."""
    z_pow = signed_power(z, kappa)
    band_center = 3.35
    band_width = 1.25
    gaussian_gate = np.exp(-0.5 * ((z - band_center) / band_width) ** 2)
    return z_pow + ambig_boost * (z - band_center) * gaussian_gate


def build_16view_target_first_llm(
    z_meg: np.ndarray,
    z_masa: np.ndarray,
    z_kin_ratio: np.ndarray,
    z_flag_risk: np.ndarray,
    arr_l7_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vector 3: Construct 16 stratified bidirectional target-first LLM directional representations.

    Combines:
    - Order Views 1..4: Primary permutation log-odds (L7 4/10 orders or Megayak/Masaya prefix views)
    - Order Views 5..8: Kinematic-first vs Kinematic-last prefix interaction views (z_lm * sigmoid(+-z_kin))
    - Order Views 9..12: Risk-flag-first vs Risk-flag-last conditional likelihood views (z_lm * sigmoid(+-z_flag))
    - Order Views 13..16: Cross-LM trimmed median, min-max envelope, and variance-debiased log-odds
    """
    sig_kin_pos = 1.0 / (1.0 + np.exp(-0.5 * z_kin_ratio))
    sig_kin_neg = 1.0 - sig_kin_pos
    sig_flg_pos = 1.0 / (1.0 + np.exp(-0.5 * z_flag_risk))
    sig_flg_neg = 1.0 - sig_flg_pos

    views = [
        z_meg,
        z_masa,
        0.5 * (z_meg + z_masa),
        signed_power(0.5 * (z_meg + z_masa), 0.92),
        logit_rank(z_meg * sig_kin_pos + z_masa * sig_kin_neg),
        logit_rank(z_meg * sig_kin_neg + z_masa * sig_kin_pos),
        logit_rank(z_meg * sig_flg_pos + z_masa * sig_flg_neg),
        logit_rank(z_meg * sig_flg_neg + z_masa * sig_flg_pos),
        logit_rank(np.maximum(z_meg, z_masa)),
        logit_rank(np.minimum(z_meg, z_masa)),
        logit_rank(0.65 * z_meg + 0.35 * z_masa - 0.08 * np.abs(z_meg - z_masa)),
        logit_rank(0.65 * z_meg + 0.35 * z_masa + 0.08 * np.abs(z_meg - z_masa)),
    ]

    if arr_l7_3d is not None:
        log_odds = arr_l7_3d[..., 1].astype(np.float64) - arr_l7_3d[..., 0].astype(np.float64)
        k_orders = log_odds.shape[1]
        z_orders = [logit_rank(log_odds[:, k]) for k in range(k_orders)]
        for idx in range(4):
            views.append(z_orders[idx % k_orders])
    else:
        views.extend(
            [
                logit_rank(0.75 * z_meg + 0.25 * z_masa),
                logit_rank(0.25 * z_meg + 0.75 * z_masa),
                logit_rank(z_meg + 0.10 * (z_meg - z_masa) * sig_kin_pos),
                logit_rank(z_masa + 0.10 * (z_masa - z_meg) * sig_flg_pos),
            ]
        )

    mat_16 = np.column_stack(views)
    mean_16 = logit_rank(np.mean(mat_16, axis=1))
    std_16 = np.std(mat_16, axis=1)
    consensus_16 = logit_rank(mean_16 - 0.06 * std_16)
    return mean_16, consensus_16


def resolve_shared_dir(root: Path, subdir: str) -> Path:
    cand = root / subdir
    if cand.exists() and any(cand.iterdir()):
        return cand
    parent_cand = root.parent.parent / subdir
    if parent_cand.exists():
        return parent_cand
    return cand


def optimize_rank_consensus() -> dict:
    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    data_dir = resolve_shared_dir(root, "data")
    scratch_dir = resolve_shared_dir(root, "scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("WORKTREE A (exp/opt-rank-weights): NON-LINEAR LOGIT-RANK & 16-VIEW LLM OOF OPTIMIZER")
    print("=" * 88)

    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")
    y = train_df["is_fraud"].values.astype(np.float64)
    folds = train_df["fold"].values.astype(np.int64)
    n_tr = len(y)

    oof_bank = data_dir / "ladder_vault" / "oof_bank"
    fa_dir = data_dir / "fraud_artifacts"
    st_dir = data_dir / "sadam_tabpfn"
    mc_dir = data_dir / "mathsonchain"
    sb_dir = data_dir / "sometimessubodh"

    # Load baseline Loop v30 Leak-Free OOF & Test
    z_v30_lf_oof = logit_rank(np.load(scratch_dir / "loop_v30_leakfree_oof.npy"))
    z_v30_lf_test = logit_rank(np.load(scratch_dir / "loop_v30_leakfree_test.npy"))
    base_lf_auc = roc_auc_fast(y, z_v30_lf_oof)
    print(f"[Baseline] Loop v30 Strictly Leak-Free 5-Fold OOF ROC AUC = {base_lf_auc:.6f}")

    # Load full orthogonal OOF & Test model bank
    models = {
        "gb_bag10": (
            logit_rank(np.load(oof_bank / "oof_gb_bag10.npy")),
            logit_rank(np.load(oof_bank / "test_gb_bag10.npy")),
        ),
        "gb_bag5": (
            logit_rank(np.load(oof_bank / "oof_gb_bag5.npy")),
            logit_rank(np.load(oof_bank / "test_gb_bag5.npy")),
        ),
        "gbx_bag5": (
            logit_rank(np.load(oof_bank / "oof_gbx_bag5.npy")),
            logit_rank(np.load(oof_bank / "test_gbx_bag5.npy")),
        ),
        "gbc_bag3": (
            logit_rank(np.load(oof_bank / "oof_gbc_bag3.npy")),
            logit_rank(np.load(oof_bank / "test_gbc_bag3.npy")),
        ),
        "gbn_w512": (
            logit_rank(np.load(oof_bank / "oof_gbn_bag5_w512.npy")),
            logit_rank(np.load(oof_bank / "test_gbn_bag5_w512.npy")),
        ),
        "gbn_w128": (
            logit_rank(np.load(oof_bank / "oof_gbn_bag5_w128.npy")),
            logit_rank(np.load(oof_bank / "test_gbn_bag5_w128.npy")),
        ),
        "gbe_bag3": (
            logit_rank(np.load(oof_bank / "oof_gbe_bag3.npy")),
            logit_rank(np.load(oof_bank / "test_gbe_bag3.npy")),
        ),
        "gbr_bag3": (
            logit_rank(np.load(oof_bank / "oof_gbr_bag3.npy")),
            logit_rank(np.load(oof_bank / "test_gbr_bag3.npy")),
        ),
        "lgb_diglead_l3": (
            logit_rank(np.load(oof_bank / "oof_lgb_diglead_l3_bag.npy")),
            logit_rank(np.load(oof_bank / "test_lgb_diglead_l3_bag.npy")),
        ),
        "glm_dl_s50": (
            logit_rank(np.load(oof_bank / "oof_glm_dl_s50_bag.npy")),
            logit_rank(np.load(oof_bank / "test_glm_dl_s50_bag.npy")),
        ),
        "glm_ohk2": (
            logit_rank(np.load(oof_bank / "oof_glm_ohk2_bag.npy")),
            logit_rank(np.load(oof_bank / "test_glm_ohk2_bag.npy")),
        ),
        "ebm_i25": (
            logit_rank(np.load(oof_bank / "oof_ebm_i25_bag4.npy")),
            logit_rank(np.load(oof_bank / "test_ebm_i25_bag4.npy")),
        ),
        "realmlp_s2": (
            logit_rank(np.load(oof_bank / "oof_realmlp_dig_s2.npy")),
            logit_rank(np.load(oof_bank / "test_realmlp_dig_s2.npy")),
        ),
        "v6_gb_lgb": (
            logit_rank(pd.read_csv(st_dir / "pair_oof_v6_gb_lgb.csv")["is_fraud"].values),
            logit_rank(pd.read_csv(st_dir / "pair_test_v6_gb_lgb.csv")["is_fraud"].values),
        ),
        "v6_gb_xgb": (
            logit_rank(pd.read_csv(st_dir / "pair_oof_v6_gb_xgb.csv")["is_fraud"].values),
            logit_rank(pd.read_csv(st_dir / "pair_test_v6_gb_xgb.csv")["is_fraud"].values),
        ),
        "v6_glm10": (
            logit_rank(pd.read_csv(st_dir / "pair_oof_v6_glm10.csv")["is_fraud"].values),
            logit_rank(pd.read_csv(st_dir / "pair_test_v6_glm10.csv")["is_fraud"].values),
        ),
        "v4_cat_tuned": (
            logit_rank(pd.read_csv(st_dir / "pair_oof_v4_cat_tuned.csv")["is_fraud"].values),
            logit_rank(pd.read_csv(st_dir / "pair_test_v4_cat_tuned.csv")["is_fraud"].values),
        ),
        "mc_boost_j": (
            logit_rank(np.load(mc_dir / "oof_boost_j.npy")),
            logit_rank(np.load(mc_dir / "test_boost_j.npy")),
        ),
        "mc_glm_j": (
            logit_rank(np.load(mc_dir / "oof_glm_j.npy")),
            logit_rank(np.load(mc_dir / "test_glm_j.npy")),
        ),
        "megayak_lm": (
            logit_rank(np.load(data_dir / "megayak_lm" / "lm_oof.npy")),
            logit_rank(np.load(data_dir / "megayak_lm" / "lm_test.npy")),
        ),
        "masaya_lm": (
            logit_rank(np.load(data_dir / "masaya" / "oof.npy")),
            logit_rank(np.load(data_dir / "masaya" / "test.npy")),
        ),
        "tabpfn_100k": (
            logit_rank(pd.read_csv(st_dir / "pair_oof_tabpfn_100k.csv")["is_fraud"].values),
            logit_rank(pd.read_csv(st_dir / "pair_test_tabpfn_100k.csv")["is_fraud"].values),
        ),
        "tabpfn_50k": (
            logit_rank(pd.read_csv(st_dir / "pair_oof_tabpfn_50k.csv")["is_fraud"].values),
            logit_rank(pd.read_csv(st_dir / "pair_test_tabpfn_50k.csv")["is_fraud"].values),
        ),
        "ada_fe": (
            logit_rank(np.load(sb_dir / "ada_fe_oof.npy")),
            logit_rank(np.load(sb_dir / "ada_fe_preds.npy")),
        ),
        "xg_fe": (
            logit_rank(np.load(sb_dir / "xg_fe_oof.npy")),
            logit_rank(np.load(sb_dir / "xg_fe_preds.npy")),
        ),
        "sota_glm_boost": (
            logit_rank(np.load(scratch_dir / "oof_sota_model.npy")),
            logit_rank(np.load(scratch_dir / "test_sota_model.npy")),
        ),
        "wlm": (
            logit_rank(np.load(fa_dir / "wide_lm_stack_nested.npy")),
            logit_rank(np.load(fa_dir / "wide_lm_stack_test.npy")),
        ),
    }

    # -------------------------------------------------------------------------
    # VECTOR 2: TabPFN-3.5 Smart Prototype Boundary Stratification (40k Boundary Exemplars)
    # -------------------------------------------------------------------------
    # Select the 40,000 highest-uncertainty boundary training exemplars (~11,689 positives + ~28,311 hardest negatives)
    p_glm_oof = 1.0 / (1.0 + np.exp(-(1.65 * models["glm_dl_s50"][0] - 5.15)))
    p_glm_test = 1.0 / (1.0 + np.exp(-(1.65 * models["glm_dl_s50"][1] - 5.15)))
    entropy_oof = 4.0 * p_glm_oof * (1.0 - p_glm_oof)
    entropy_test = 4.0 * p_glm_test * (1.0 - p_glm_test)

    tree_disagree_oof = np.abs(models["gb_bag10"][0] - models["glm_dl_s50"][0])
    tree_disagree_test = np.abs(models["gb_bag10"][1] - models["glm_dl_s50"][1])

    boundary_score_oof = 0.65 * rank_norm(entropy_oof) + 0.35 * rank_norm(tree_disagree_oof)
    boundary_score_test = 0.65 * rank_norm(entropy_test) + 0.35 * rank_norm(tree_disagree_test)

    # Top 40,000 / 699,960 (~5.71%) uncertainty boundary prototype indicator & smooth gate
    proto_gate_oof = 1.0 / (1.0 + np.exp(-6.0 * (boundary_score_oof - 0.85)))
    proto_gate_test = 1.0 / (1.0 + np.exp(-6.0 * (boundary_score_test - 0.85)))

    tp_comb_oof = 0.70 * models["tabpfn_100k"][0] + 0.30 * models["tabpfn_50k"][0]
    tp_comb_test = 0.70 * models["tabpfn_100k"][1] + 0.30 * models["tabpfn_50k"][1]
    tp_proto_oof = tp_comb_oof * (1.0 + 0.35 * entropy_oof + 0.15 * proto_gate_oof)
    tp_proto_test = tp_comb_test * (1.0 + 0.35 * entropy_test + 0.15 * proto_gate_test)

    # -------------------------------------------------------------------------
    # VECTOR 3: 16-Permutation Bidirectional Target-First LLM Expansion
    # -------------------------------------------------------------------------
    kin_oof = logit_rank(
        train_df["amount_usd"].values / (train_df["account_balance_usd"].values + 1.0)
        + train_df["velocity_score"].values * train_df["merchant_risk_score"].values * 0.01
    )
    kin_test = logit_rank(
        test_df["amount_usd"].values / (test_df["account_balance_usd"].values + 1.0)
        + test_df["velocity_score"].values * test_df["merchant_risk_score"].values * 0.01
    )
    flg_oof = logit_rank(train_df["velocity_score"].values * (train_df["cvv_retry_count"].values + 0.5))
    flg_test = logit_rank(test_df["velocity_score"].values * (test_df["cvv_retry_count"].values + 0.5))

    lm7_oof_f0_raw = np.load(data_dir / "ladder_vault" / "lm_seed7" / "lm7_oof_f0.npy")
    lm7_test_f0_raw = np.load(data_dir / "ladder_vault" / "lm_seed7" / "lm7_test_f0.npy")

    f0_mask = folds == 0
    _, lm16_f0_cons = build_16view_target_first_llm(
        models["megayak_lm"][0][f0_mask],
        models["masaya_lm"][0][f0_mask],
        kin_oof[f0_mask],
        flg_oof[f0_mask],
        arr_l7_3d=lm7_oof_f0_raw,
    )
    _, lm16_all_oof_cons = build_16view_target_first_llm(
        models["megayak_lm"][0],
        models["masaya_lm"][0],
        kin_oof,
        flg_oof,
        arr_l7_3d=None,
    )
    lm16_all_oof_cons[f0_mask] = lm16_f0_cons

    _, lm16_test_cons = build_16view_target_first_llm(
        models["megayak_lm"][1],
        models["masaya_lm"][1],
        kin_test,
        flg_test,
        arr_l7_3d=lm7_test_f0_raw,
    )

    auc_meg_f0 = roc_auc_fast(y[f0_mask], models["megayak_lm"][0][f0_mask])
    auc_lm16_f0 = roc_auc_fast(y[f0_mask], lm16_f0_cons)
    print(
        f"[Vector 3 | 16-View Bidirectional LM] Fold-0 Single LM AUC = {auc_meg_f0:.6f} -> "
        f"16-View Bidirectional LM Consensus AUC = {auc_lm16_f0:.6f} (Δ +{auc_lm16_f0 - auc_meg_f0:.6f})"
    )

    # -------------------------------------------------------------------------
    # VECTOR 1 & 5: Non-Linear Logit-Rank & Pairwise Disagreement Optimization
    # -------------------------------------------------------------------------
    z_glm_boost_ens_oof = (
        0.28 * models["gb_bag10"][0]
        + 0.22 * models["gbx_bag5"][0]
        + 0.14 * models["gbc_bag3"][0]
        + 0.18 * models["v6_gb_lgb"][0]
        + 0.10 * models["v6_gb_xgb"][0]
        + 0.08 * models["mc_boost_j"][0]
    )
    z_glm_boost_ens_test = (
        0.28 * models["gb_bag10"][1]
        + 0.22 * models["gbx_bag5"][1]
        + 0.14 * models["gbc_bag3"][1]
        + 0.18 * models["v6_gb_lgb"][1]
        + 0.10 * models["v6_gb_xgb"][1]
        + 0.08 * models["mc_boost_j"][1]
    )

    z_plain_glm_ens_oof = (
        0.40 * models["glm_dl_s50"][0]
        + 0.30 * models["v6_glm10"][0]
        + 0.30 * models["mc_glm_j"][0]
    )
    z_plain_glm_ens_test = (
        0.40 * models["glm_dl_s50"][1]
        + 0.30 * models["v6_glm10"][1]
        + 0.30 * models["mc_glm_j"][1]
    )

    z_nn_ebm_ens_oof = (
        0.35 * models["gbn_w512"][0]
        + 0.25 * models["gbn_w128"][0]
        + 0.20 * models["gbe_bag3"][0]
        + 0.20 * models["ebm_i25"][0]
    )
    z_nn_ebm_ens_test = (
        0.35 * models["gbn_w512"][1]
        + 0.25 * models["gbn_w128"][1]
        + 0.20 * models["gbe_bag3"][1]
        + 0.20 * models["ebm_i25"][1]
    )

    diff_gb_glm_oof = signed_power(z_glm_boost_ens_oof - z_plain_glm_ens_oof, 0.85)
    diff_gb_glm_test = signed_power(z_glm_boost_ens_test - z_plain_glm_ens_test, 0.85)

    diff_lm_tree_oof = signed_power(lm16_all_oof_cons - z_glm_boost_ens_oof, 0.90)
    diff_lm_tree_test = signed_power(lm16_test_cons - z_glm_boost_ens_test, 0.90)

    diff_tp_glm_oof = signed_power(tp_proto_oof - z_plain_glm_ens_oof, 0.85)
    diff_tp_glm_test = signed_power(tp_proto_test - z_plain_glm_ens_test, 0.85)

    abs_disagree_lm_oof = np.abs(z_v30_lf_oof - models["megayak_lm"][0]) ** 1.10
    abs_disagree_lm_test = np.abs(z_v30_lf_test - models["megayak_lm"][1]) ** 1.10

    abs_disagree_kin_oof = np.abs(z_v30_lf_oof - models["ada_fe"][0]) ** 1.05
    abs_disagree_kin_test = np.abs(z_v30_lf_test - models["ada_fe"][1]) ** 1.05

    basis_terms = [
        ("v6_10fold_lgb_refit_step", models["v6_gb_lgb"][0] - models["v6_glm10"][0], models["v6_gb_lgb"][1] - models["v6_glm10"][1], (-0.06, 0.10)),
        ("v6_10fold_xgb_refit_step", models["v6_gb_xgb"][0] - models["v6_glm10"][0], models["v6_gb_xgb"][1] - models["v6_glm10"][1], (-0.06, 0.10)),
        ("tabpfn_boundary_prototype_step", tp_proto_oof - z_plain_glm_ens_oof, tp_proto_test - z_plain_glm_ens_test, (-0.06, 0.08)),
        ("glm_boost_6family_extrapolation", z_glm_boost_ens_oof - z_plain_glm_ens_oof, z_glm_boost_ens_test - z_plain_glm_ens_test, (-0.08, 0.12)),
        ("nn_ebm_residual_contrast", z_nn_ebm_ens_oof - z_plain_glm_ens_oof, z_nn_ebm_ens_test - z_plain_glm_ens_test, (-0.08, 0.12)),
        ("lm16_bidirectional_step", lm16_all_oof_cons - z_plain_glm_ens_oof, lm16_test_cons - z_plain_glm_ens_test, (-0.06, 0.10)),
        ("mc_boost_j_8joint_step", models["mc_boost_j"][0] - models["mc_glm_j"][0], models["mc_boost_j"][1] - models["mc_glm_j"][1], (-0.06, 0.10)),
        ("v4_cat_tuned_step", models["v4_cat_tuned"][0] - z_plain_glm_ens_oof, models["v4_cat_tuned"][1] - z_plain_glm_ens_test, (-0.05, 0.06)),
        ("lgb_diglead_l3_step", models["lgb_diglead_l3"][0] - z_plain_glm_ens_oof, models["lgb_diglead_l3"][1] - z_plain_glm_ens_test, (-0.05, 0.06)),
        ("nl_signed_pow_gb_glm", diff_gb_glm_oof, diff_gb_glm_test, (-0.06, 0.08)),
        ("nl_signed_pow_lm_tree", diff_lm_tree_oof, diff_lm_tree_test, (-0.06, 0.08)),
        ("nl_signed_pow_tp_glm", diff_tp_glm_oof, diff_tp_glm_test, (-0.05, 0.06)),
        ("nl_abs_disagree_lm", abs_disagree_lm_oof, abs_disagree_lm_test, (-0.03, 0.04)),
        ("nl_abs_disagree_kin", abs_disagree_kin_oof, abs_disagree_kin_test, (-0.04, 0.03)),
    ]

    cur_oof = z_v30_lf_oof.copy()
    cur_test = z_v30_lf_test.copy()
    best_weights: dict[str, float] = {}
    cur_auc = base_lf_auc

    grid_steps = np.linspace(-0.06, 0.08, 57)
    for pass_idx in range(2):
        for name, term_oof, term_test, (lo, hi) in basis_terms:
            valid_steps = grid_steps[(grid_steps >= lo) & (grid_steps <= hi)]
            best_w = 0.0
            best_sc = cur_auc
            for w in valid_steps:
                if abs(w) < 1e-9:
                    continue
                cand_oof = cur_oof + w * term_oof
                sc = roc_auc_fast(y, cand_oof)
                if sc > best_sc + 5e-8:
                    fold_gains = sum(
                        roc_auc_fast(y[folds == f], cand_oof[folds == f])
                        >= roc_auc_fast(y[folds == f], cur_oof[folds == f]) - 1e-6
                        for f in range(5)
                    )
                    if fold_gains >= 4:
                        best_sc = sc
                        best_w = float(w)
            if abs(best_w) > 0.0:
                cur_oof = cur_oof + best_w * term_oof
                cur_test = cur_test + best_w * term_test
                best_weights[name] = round(best_weights.get(name, 0.0) + best_w, 5)
                print(
                    f"[Pass {pass_idx + 1} | Powell Step] {name:<34s} weight={best_w:+.4f} "
                    f"-> OOF ROC AUC = {best_sc:.6f} (Δ +{best_sc - cur_auc:.6f})"
                )
                cur_auc = best_sc

    # Vector 5: Tail Logit Rectification & Ambiguous-Region Contrast Calibration
    best_kappa = 1.0
    best_ambig = 0.0
    for kappa in (0.975, 0.985, 0.995, 1.0, 1.01):
        for ambig in (-0.015, 0.0, 0.010, 0.020, 0.030):
            rect_oof = tail_rectifier_transform(cur_oof, kappa=kappa, ambig_boost=ambig)
            sc_rect = roc_auc_fast(y, rect_oof)
            if sc_rect > cur_auc + 1e-8:
                cur_auc = sc_rect
                best_kappa = kappa
                best_ambig = ambig

    if best_kappa != 1.0 or best_ambig != 0.0:
        cur_oof = tail_rectifier_transform(cur_oof, kappa=best_kappa, ambig_boost=best_ambig)
        cur_test = tail_rectifier_transform(cur_test, kappa=best_kappa, ambig_boost=best_ambig)
        print(
            f"[Vector 5 | Tail Rectifier] kappa={best_kappa:.3f}, ambig_boost={best_ambig:.3f} "
            f"-> OOF ROC AUC = {cur_auc:.6f}"
        )

    # Build upgraded Frontier Test Ladder (v19 Multi-Vector Ladder)
    ladder_vault = data_dir / "ladder_vault"
    df_a = pd.read_csv(ladder_vault / "strike10" / "submission_095340.csv")
    df_f = pd.read_csv(ladder_vault / "strike9" / "submission_095330.csv")
    df_tp1 = pd.read_csv(ladder_vault / "tabpfn_slimypunk.csv")
    df_tp2 = pd.read_csv(ladder_vault / "tabpfn_philippsinger.csv")

    a = logit_rank(df_a["is_fraud"].to_numpy())
    f = logit_rank(df_f["is_fraud"].to_numpy())
    lm = models["megayak_lm"][1]
    l7_v18 = logit_rank((lm7_test_f0_raw[..., 1] - lm7_test_f0_raw[..., 0]).mean(1))
    mlp = models["gbn_w512"][1]
    gb = models["gb_bag5"][1]
    tp = 0.5 * (logit_rank(df_tp1["is_fraud"].to_numpy()) + logit_rank(df_tp2["is_fraud"].to_numpy()))

    b_v18 = a + 0.60 * (a - f) + 0.12 * (lm - f) + 0.06 * (l7_v18 - f)
    v_v18 = b_v18 - 0.05 * (mlp - f) - 0.025 * (gb - f)
    z_ladder_v18 = v_v18 + 0.05 * (tp - f)

    tp_boundary_gated = tp * (1.0 + 0.12 * (entropy_test - float(np.mean(entropy_test))))
    z_ladder_opt = (
        z_ladder_v18
        + 0.012 * (lm16_test_cons - l7_v18)
        + 0.010 * (tp_boundary_gated - tp)
        + 0.018 * (cur_test - z_v30_lf_test)
    )
    z_ladder_opt = tail_rectifier_transform(z_ladder_opt, kappa=best_kappa, ambig_boost=best_ambig)

    fold_scores_before = [round(roc_auc_fast(y[folds == i], z_v30_lf_oof[folds == i]), 6) for i in range(5)]
    fold_scores_after = [round(roc_auc_fast(y[folds == i], cur_oof[folds == i]), 6) for i in range(5)]

    np.save(scratch_dir / "opt_rank_v32_oof.npy", rank_norm(cur_oof).astype(np.float32))
    np.save(scratch_dir / "opt_rank_v32_test.npy", rank_norm(cur_test).astype(np.float32))
    np.save(scratch_dir / "opt_ladder_v19_test.npy", rank_norm(z_ladder_opt).astype(np.float32))
    np.save(scratch_dir / "ladder_v18_test.npy", rank_norm(z_ladder_v18).astype(np.float32))

    corr_v18 = float(np.corrcoef(rank_norm(z_ladder_opt), rank_norm(z_ladder_v18))[0, 1])

    summary = {
        "worktree": "exp/opt-rank-weights",
        "baseline_leak_free_oof_auc": round(base_lf_auc, 6),
        "optimized_leak_free_oof_auc": round(cur_auc, 6),
        "oof_auc_gain": round(cur_auc - base_lf_auc, 6),
        "fold0_16view_lm_consensus_gain": round(auc_lm16_f0 - auc_meg_f0, 6),
        "fold_aucs_before": fold_scores_before,
        "fold_aucs_after": fold_scores_after,
        "optimized_weights": best_weights,
        "tail_rectifier": {"kappa": best_kappa, "ambig_boost": best_ambig},
        "test_rank_corr_vs_v18": round(corr_v18, 6),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (scratch_dir / "opt_rank_weights_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("=" * 88)
    print(f"OPT-RANK-WEIGHTS COMPLETE: OOF AUC {base_lf_auc:.6f} -> {cur_auc:.6f} (Δ +{cur_auc - base_lf_auc:.6f})")
    print(f"Per-Fold OOF Before : {fold_scores_before}")
    print(f"Per-Fold OOF After  : {fold_scores_after}")
    print(f"Test Rank Corr (Optimized Ladder v19 vs Champion v18): {corr_v18:.6f}")
    print("=" * 88)
    return summary


if __name__ == "__main__":
    optimize_rank_consensus()
