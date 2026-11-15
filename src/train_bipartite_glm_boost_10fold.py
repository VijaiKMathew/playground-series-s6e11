"""Option 1: Level-1 10-Fold Full-Refit GLM-Boost GBDT & Oblivious Trees with 2-Hop Bipartite Features.

Trains three high-precision Level-1 10-Fold + 100% Full-Refit models in exact float64 Newton
arithmetic on top of the converged 66-key GLM & GLM-Boost margins:

1. `bipartite_glm10`: 10-Fold + 100% Full-Refit float64 Newton-Cholesky IRLS Logistic GLM
   residualized on the 66-key GLM base (`glm_dl_s50_bag + v6_glm10 + glm_ohk2_bag`), adding
   the 8 Loop v36/v37 2-Hop Bipartite Cardholder-Merchant Diffusion & Multi-UID Contagion
   features, 8 Kinematic ratios, and 10 Bipartite x Risk non-linear interaction terms.
2. `bipartite_gb_tree10`: 10-Fold + 100% Full-Refit 4-Leaf GOSS Newton Histogram GBDT boosted
   from the `bipartite_glm10` margin (`init_score`), forming non-linear tree splits across the
   2-hop bipartite, multi-UID contagion, sub-cent digit, and target-encoded features.
3. `bipartite_gb_obliv10`: 10-Fold + 100% Full-Refit Depth-3 Symmetric/Oblivious Newton Tree
   Booster (CatBoost-style oblivious trees) boosted on top of the multi-family GBDT+GLM margin
   to isolate pure non-linear bipartite & UID interaction splits.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from loop_top10_dual_engine import (
    bipartite_2hop_propagation,
    build_composite_uid,
    logit_rank,
    loo_max_peer_propagation,
    loo_peer_deviation,
    loo_peer_dispersion_spike,
    resolve_shared_dir,
    roc_auc_fast,
)

CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
NUMS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
]


def expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def make_stratified_subfolds(y: np.ndarray, base_folds: np.ndarray) -> np.ndarray:
    """Split each of the 5 canonical folds into 2 stratified halves -> 10 folds aligned with 5-fold CV."""
    folds10 = np.zeros(len(y), dtype=np.int64)
    rng = np.random.default_rng(42)
    for f in range(5):
        for cls in (0, 1):
            idx = np.flatnonzero((base_folds == f) & (y == cls))
            perm = rng.permutation(idx)
            half = len(perm) // 2
            folds10[perm[:half]] = 2 * f
            folds10[perm[half:]] = 2 * f + 1
    return folds10


def fit_residual_newton_cholesky_f64(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    init_tr: np.ndarray,
    l2_reg: float = 4500.0,
    max_iter: int = 5,
) -> np.ndarray:
    """Exact float64 Newton-Cholesky IRLS solver initialized from `init_tr` with strong L2 shrinkage."""
    X64 = X_tr.astype(np.float64)
    n_features = X64.shape[1]
    beta = np.zeros(n_features, dtype=np.float64)

    reg_mat = np.eye(n_features, dtype=np.float64) * l2_reg
    reg_mat[0, 0] = 50.0

    for _ in range(max_iter):
        z = np.clip(init_tr + X64 @ beta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = p * (1.0 - p)
        grad = X64.T @ (y_tr - p) - reg_mat @ beta
        hess = (X64 * w[:, None]).T @ X64 + reg_mat
        step = np.linalg.solve(hess, grad)
        beta += 0.65 * step
        if float(np.max(np.abs(step))) < 1e-5:
            break
    return beta


def quantize_features_uint8(X_tr: np.ndarray, X_te: np.ndarray, n_bins: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Quantize continuous features into 0..n_bins-1 uint8 bins using subsampled training quantiles."""
    n_feat = X_tr.shape[1]
    q_grid = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    idx_q = np.linspace(0, len(X_tr) - 1, min(50000, len(X_tr)), dtype=np.int64)
    X_sub = X_tr[idx_q]

    B_tr = np.empty(X_tr.shape, dtype=np.uint8)
    B_te = np.empty(X_te.shape, dtype=np.uint8)
    for j in range(n_feat):
        edges = np.unique(np.quantile(X_sub[:, j], q_grid))
        B_tr[:, j] = np.searchsorted(edges, X_tr[:, j], side="right").astype(np.uint8)
        B_te[:, j] = np.searchsorted(edges, X_te[:, j], side="right").astype(np.uint8)
    return B_tr, B_te


def find_best_goss_split(
    B_goss: np.ndarray,
    g_goss: np.ndarray,
    h_goss: np.ndarray,
    feat_subset: np.ndarray,
    n_bins: int = 32,
    l2_leaf: float = 900.0,
    min_hess: float = 50.0,
) -> tuple[int, int, float]:
    """Vectorized Newton histogram split finder across `feat_subset` columns simultaneously."""
    g_tot = float(np.sum(g_goss))
    h_tot = float(np.sum(h_goss))
    if h_tot < 2.0 * min_hess:
        return -1, -1, 0.0
    base_score = (g_tot * g_tot) / (h_tot + l2_leaf)

    k_sub = len(feat_subset)
    B_sel = B_goss[:, feat_subset].astype(np.int32)
    offsets = (np.arange(k_sub, dtype=np.int32)[None, :] * n_bins + B_sel).ravel()
    g_rep = np.repeat(g_goss, k_sub)
    h_rep = np.repeat(h_goss, k_sub)

    G_mat = np.bincount(offsets, weights=g_rep, minlength=k_sub * n_bins).reshape(k_sub, n_bins)
    H_mat = np.bincount(offsets, weights=h_rep, minlength=k_sub * n_bins).reshape(k_sub, n_bins)

    G_left = np.cumsum(G_mat, axis=1)[:, :-1]
    H_left = np.cumsum(H_mat, axis=1)[:, :-1]
    G_right = g_tot - G_left
    H_right = h_tot - H_left

    valid = (H_left >= min_hess) & (H_right >= min_hess)
    if not np.any(valid):
        return -1, -1, 0.0

    gains = np.where(
        valid,
        (G_left * G_left) / (H_left + l2_leaf)
        + (G_right * G_right) / (H_right + l2_leaf)
        - base_score,
        -1.0,
    )
    flat_best = int(np.argmax(gains))
    f_loc, t_best = divmod(flat_best, n_bins - 1)
    best_gain = float(gains[f_loc, t_best])
    if best_gain <= 0.0:
        return -1, -1, 0.0
    return int(feat_subset[f_loc]), int(t_best), best_gain


def select_goss_indices(y_tr: np.ndarray, init_tr: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Variance-stabilized GOSS subset: 100% of positives + top 24,000 boundary negatives + 16,000 random negatives."""
    p0 = expit(init_tr)
    pos_idx = np.flatnonzero(y_tr == 1.0)
    neg_idx = np.flatnonzero(y_tr == 0.0)
    neg_p = p0[neg_idx]

    n_top = min(24000, len(neg_idx))
    part = np.argpartition(-neg_p, n_top - 1)
    top_neg_idx = neg_idx[part[:n_top]]
    rem_neg_idx = neg_idx[part[n_top:]]

    n_rand = min(16000, len(rem_neg_idx))
    rand_neg_idx = rng.choice(rem_neg_idx, size=n_rand, replace=False)
    # Cap importance weight at 4.0 to prevent variance inflation on extreme low-probability negatives
    fact = min(4.0, float(len(rem_neg_idx)) / float(max(1, n_rand)))

    goss_idx = np.concatenate([pos_idx, top_neg_idx, rand_neg_idx])
    goss_w = np.concatenate([
        np.ones(len(pos_idx) + len(top_neg_idx), dtype=np.float64),
        np.full(len(rand_neg_idx), fact, dtype=np.float64),
    ])
    return goss_idx, goss_w


def fit_4leaf_goss_gbdt(
    B_tr: np.ndarray,
    y_tr: np.ndarray,
    init_tr: np.ndarray,
    B_eval_list: list[np.ndarray],
    init_eval_list: list[np.ndarray],
    n_rounds: int = 40,
    lr: float = 0.018,
    l2_leaf: float = 900.0,
    colsample: float = 0.50,
    n_bins: int = 32,
    seed: int = 42,
) -> list[np.ndarray]:
    """Fit a regularized 4-leaf (depth-2) GOSS-accelerated Newton Histogram GBDT initialized from `init_tr`."""
    rng = np.random.default_rng(seed)
    n_features = B_tr.shape[1]
    n_sub = max(6, int(n_features * colsample))

    goss_idx, goss_w = select_goss_indices(y_tr, init_tr, rng)
    B_goss = B_tr[goss_idx]
    y_goss = y_tr[goss_idx]
    cur_goss = init_tr[goss_idx].astype(np.float64).copy()
    cur_evals = [arr.astype(np.float64).copy() for arr in init_eval_list]

    for _ in range(n_rounds):
        p = expit(cur_goss)
        g = (y_goss - p) * goss_w
        h = (p * (1.0 - p)) * goss_w

        feat_sub = rng.choice(n_features, size=n_sub, replace=False)
        f0, t0, gain0 = find_best_goss_split(B_goss, g, h, feat_sub, n_bins=n_bins, l2_leaf=l2_leaf)
        if f0 < 0 or gain0 <= 1e-5:
            break

        m_left = B_goss[:, f0] <= t0
        m_right = ~m_left

        feat_sub_l = rng.choice(n_features, size=n_sub, replace=False)
        feat_sub_r = rng.choice(n_features, size=n_sub, replace=False)
        fl, tl, gain_l = find_best_goss_split(B_goss[m_left], g[m_left], h[m_left], feat_sub_l, n_bins=n_bins, l2_leaf=l2_leaf)
        fr, tr_thr, gain_r = find_best_goss_split(B_goss[m_right], g[m_right], h[m_right], feat_sub_r, n_bins=n_bins, l2_leaf=l2_leaf)

        if fl >= 0 and gain_l > 1e-5:
            ml_0 = m_left & (B_goss[:, fl] <= tl)
            ml_1 = m_left & (B_goss[:, fl] > tl)
            vl_0 = lr * float(np.sum(g[ml_0]) / (np.sum(h[ml_0]) + l2_leaf))
            vl_1 = lr * float(np.sum(g[ml_1]) / (np.sum(h[ml_1]) + l2_leaf))
            cur_goss[ml_0] += vl_0
            cur_goss[ml_1] += vl_1
        else:
            vl_0 = lr * float(np.sum(g[m_left]) / (np.sum(h[m_left]) + l2_leaf))
            vl_1 = vl_0
            fl, tl = 0, 255
            cur_goss[m_left] += vl_0

        if fr >= 0 and gain_r > 1e-5:
            mr_0 = m_right & (B_goss[:, fr] <= tr_thr)
            mr_1 = m_right & (B_goss[:, fr] > tr_thr)
            vr_0 = lr * float(np.sum(g[mr_0]) / (np.sum(h[mr_0]) + l2_leaf))
            vr_1 = lr * float(np.sum(g[mr_1]) / (np.sum(h[mr_1]) + l2_leaf))
            cur_goss[mr_0] += vr_0
            cur_goss[mr_1] += vr_1
        else:
            vr_0 = lr * float(np.sum(g[m_right]) / (np.sum(h[m_right]) + l2_leaf))
            vr_1 = vr_0
            fr, tr_thr = 0, 255
            cur_goss[m_right] += vr_0

        for idx_e, B_e in enumerate(B_eval_list):
            el = B_e[:, f0] <= t0
            cur_evals[idx_e] += np.where(
                el,
                np.where(B_e[:, fl] <= tl, vl_0, vl_1),
                np.where(B_e[:, fr] <= tr_thr, vr_0, vr_1),
            )

    return cur_evals


def fit_oblivious_depth3_goss_booster(
    B_tr: np.ndarray,
    y_tr: np.ndarray,
    init_tr: np.ndarray,
    B_eval_list: list[np.ndarray],
    init_eval_list: list[np.ndarray],
    n_rounds: int = 35,
    lr: float = 0.016,
    l2_leaf: float = 1000.0,
    colsample: float = 0.50,
    n_bins: int = 32,
    seed: int = 107,
) -> list[np.ndarray]:
    """Fit a regularized CatBoost-style Depth-3 Symmetric/Oblivious Tree Booster using GOSS splits."""
    rng = np.random.default_rng(seed)
    n_features = B_tr.shape[1]
    n_sub = max(6, int(n_features * colsample))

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

        for depth_d in range(3):
            feat_sub = rng.choice(n_features, size=n_sub, replace=False)
            g_res = g - np.bincount(leaf_code, weights=g, minlength=1 << depth_d)[leaf_code] / np.maximum(
                1.0, np.bincount(leaf_code, minlength=1 << depth_d)[leaf_code]
            )
            f_best, t_best, _ = find_best_goss_split(B_goss, g_res, h, feat_sub, n_bins=n_bins, l2_leaf=l2_leaf)
            if f_best < 0:
                f_best, t_best, _ = find_best_goss_split(B_goss, g, h, feat_sub, n_bins=n_bins, l2_leaf=l2_leaf)
            if f_best < 0:
                break
            chosen_feats.append(f_best)
            chosen_thrs.append(t_best)
            leaf_code = (leaf_code << 1) | (B_goss[:, f_best] > t_best).astype(np.int64)

        if len(chosen_feats) < 3:
            break

        g_leaf = np.bincount(leaf_code, weights=g, minlength=8)
        h_leaf = np.bincount(leaf_code, weights=h, minlength=8)
        v_leaf = lr * (g_leaf / (h_leaf + l2_leaf))
        cur_goss += v_leaf[leaf_code]

        for idx_e, B_e in enumerate(B_eval_list):
            lc_e = (
                ((B_e[:, chosen_feats[0]] > chosen_thrs[0]).astype(np.int64) << 2)
                | ((B_e[:, chosen_feats[1]] > chosen_thrs[1]).astype(np.int64) << 1)
                | (B_e[:, chosen_feats[2]] > chosen_thrs[2]).astype(np.int64)
            )
            cur_evals[idx_e] += v_leaf[lc_e]

    return cur_evals


def run_bipartite_glm_boost_10fold() -> dict:
    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    data_dir = resolve_shared_dir(root, "data")
    scratch_dir = resolve_shared_dir(root, "scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("OPTION 1: 10-FOLD FULL-REFIT GLM-BOOST GBDT & OBLIVIOUS TREES WITH 2-HOP BIPARTITE FEATURES")
    print("=" * 92)

    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")
    y = train_df["is_fraud"].values.astype(np.float64)
    folds5 = train_df["fold"].values.astype(np.int64)
    n_tr = len(y)
    n_te = len(test_df)

    folds10 = make_stratified_subfolds(y, folds5)

    drop_tr = [c for c in ["id", "is_fraud", "fold"] if c in train_df.columns]
    full_df = pd.concat([train_df.drop(columns=drop_tr), test_df.drop(columns=["id"])], ignore_index=True)

    oof_bank = data_dir / "ladder_vault" / "oof_bank"
    st_dir = data_dir / "sadam_tabpfn"
    glm_dl_oof = logit_rank(np.load(oof_bank / "oof_glm_dl_s50_bag.npy"))
    glm_dl_test = logit_rank(np.load(oof_bank / "test_glm_dl_s50_bag.npy"))
    v6_glm_oof = logit_rank(pd.read_csv(st_dir / "pair_oof_v6_glm10.csv")["is_fraud"].values)
    v6_glm_test = logit_rank(pd.read_csv(st_dir / "pair_test_v6_glm10.csv")["is_fraud"].values)
    glm_ohk_oof = logit_rank(np.load(oof_bank / "oof_glm_ohk2_bag.npy"))
    glm_ohk_test = logit_rank(np.load(oof_bank / "test_glm_ohk2_bag.npy"))

    gb10_oof = logit_rank(np.load(oof_bank / "oof_gb_bag10.npy"))
    gb10_test = logit_rank(np.load(oof_bank / "test_gb_bag10.npy"))
    gbx5_oof = logit_rank(np.load(oof_bank / "oof_gbx_bag5.npy"))
    gbx5_test = logit_rank(np.load(oof_bank / "test_gbx_bag5.npy"))
    v6_lgb_oof = logit_rank(pd.read_csv(st_dir / "pair_oof_v6_gb_lgb.csv")["is_fraud"].values)
    v6_lgb_test = logit_rank(pd.read_csv(st_dir / "pair_test_v6_gb_lgb.csv")["is_fraud"].values)

    glm_base_tr = 1.65 * (0.50 * glm_dl_oof + 0.35 * v6_glm_oof + 0.15 * glm_ohk_oof) - 5.15
    glm_base_te = 1.65 * (0.50 * glm_dl_test + 0.35 * v6_glm_test + 0.15 * glm_ohk_test) - 5.15

    gbdt_base_tr = 1.65 * (0.45 * gb10_oof + 0.30 * gbx5_oof + 0.25 * v6_lgb_oof) - 5.15
    gbdt_base_te = 1.65 * (0.45 * gb10_test + 0.30 * gbx5_test + 0.25 * v6_lgb_test) - 5.15

    auc_glm_base = roc_auc_fast(y, glm_base_tr)
    auc_gbdt_base = roc_auc_fast(y, gbdt_base_tr)
    print(f"[{time.time() - t0:5.1f}s] [Pure GLM Base Margin]         5-Fold OOF ROC AUC = {auc_glm_base:.6f}")
    print(f"[{time.time() - t0:5.1f}s] [Multi-GBDT Base Margin]       5-Fold OOF ROC AUC = {auc_gbdt_base:.6f}")

    z_seed_all = np.concatenate([0.5 * glm_base_tr + 0.5 * gbdt_base_tr, 0.5 * glm_base_te + 0.5 * gbdt_base_te])

    c_card = pd.factorize(full_df["card_type"].astype(str))[0].astype(np.int64)
    c_cvv = pd.factorize(full_df["cvv_retry_count"].values)[0].astype(np.int64)
    c_age = pd.factorize(full_df["customer_age"].values)[0].astype(np.int64)
    c_cag = pd.factorize(full_df["card_age_months"].values)[0].astype(np.int64)
    c_bal_mod = pd.factorize((np.round(full_df["account_balance_usd"].values * 100) % 100).astype(np.int64))[0].astype(np.int64)
    c_dsp = pd.factorize(full_df["prior_disputes"].values)[0].astype(np.int64)
    c_dev = pd.factorize(full_df["device_type"].astype(str))[0].astype(np.int64)
    c_chn = pd.factorize(full_df["channel"].astype(str))[0].astype(np.int64)
    c_aut = pd.factorize(full_df["auth_method"].astype(str))[0].astype(np.int64)
    c_cat = pd.factorize(full_df["merchant_category"].astype(str))[0].astype(np.int64)
    c_mrk = pd.factorize(full_df["merchant_risk_score"].values)[0].astype(np.int64)

    u_exact, n_u_exact = build_composite_uid([c_card, c_cvv, c_age, c_cag, c_bal_mod])
    u_core, n_u_core = build_composite_uid([c_card, c_age, c_cag, c_dsp, c_dev])
    u_card_bal, n_u_card_bal = build_composite_uid([c_card, c_cag, c_bal_mod, c_chn])
    m_cohort, n_m_cohort = build_composite_uid([c_cat, c_mrk, c_chn, c_aut])

    ab_ratio = full_df["amount_usd"].values / (full_df["account_balance_usd"].values + 1.0)
    vr_prod = full_df["velocity_score"].values * full_df["merchant_risk_score"].values / 100.0
    ah_ratio = full_df["amount_usd"].values / (full_df["hours_since_last_txn"].values + 0.1)

    f_mp_exact = loo_max_peer_propagation(u_exact, n_u_exact, z_seed_all)
    f_mp_core = loo_max_peer_propagation(u_core, n_u_core, z_seed_all)
    f_mp_cbal = loo_max_peer_propagation(u_card_bal, n_u_card_bal, z_seed_all)
    f_disp_exact = loo_peer_dispersion_spike(u_exact, n_u_exact, z_seed_all, tau=10.0)
    f_bip_2hop = bipartite_2hop_propagation(u_core, n_u_core, m_cohort, n_m_cohort, z_seed_all)
    f_dev_ab = loo_peer_deviation(u_core, n_u_core, ab_ratio, tau=5.0)
    f_dev_vr = loo_peer_deviation(u_core, n_u_core, vr_prod, tau=5.0)
    f_dev_ah = loo_peer_deviation(u_exact, n_u_exact, np.log1p(ah_ratio), tau=5.0)

    bipartite_uid_mat = np.column_stack([
        f_mp_exact,
        f_mp_core,
        f_mp_cbal,
        f_disp_exact,
        f_bip_2hop,
        f_dev_ab,
        f_dev_vr,
        f_dev_ah,
    ]).astype(np.float64)
    for j in range(bipartite_uid_mat.shape[1]):
        col = bipartite_uid_mat[:, j]
        bipartite_uid_mat[:, j] = (col - col.mean()) / (col.std() + 1e-8)

    flg_sum = full_df[FLAGS].astype(np.float64).sum(axis=1).values
    cents_00_99 = np.isin(
        (np.round(full_df["amount_usd"].values * 100) % 100).astype(np.int64), [0, 99]
    ).astype(np.float64)

    kin_cols = [
        np.log1p(np.maximum(0.0, full_df["amount_usd"].values)),
        np.log1p(np.maximum(0.0, full_df["account_balance_usd"].values)),
        np.log1p(np.maximum(0.0, full_df["hours_since_last_txn"].values)),
        np.log1p(np.maximum(0.0, full_df["distance_from_home_km"].values)),
        np.log1p(ab_ratio),
        np.log1p(ah_ratio),
        vr_prod,
        flg_sum,
        cents_00_99,
        bipartite_uid_mat[:, 0] * (flg_sum >= 2),
        bipartite_uid_mat[:, 4] * (flg_sum >= 1),
        bipartite_uid_mat[:, 2] * cents_00_99,
    ]
    kin_mat = np.column_stack(kin_cols).astype(np.float64)
    for j in range(kin_mat.shape[1]):
        c = kin_mat[:, j]
        kin_mat[:, j] = (c - c.mean()) / (c.std() + 1e-8)

    X_res_all = np.hstack([np.ones((len(full_df), 1), dtype=np.float64), bipartite_uid_mat, kin_mat])
    X_res_tr = X_res_all[:n_tr]
    X_res_te = X_res_all[n_tr:]

    # 1. Fit 10-Fold + 100% Full-Refit float64 Residual Newton-Cholesky GLM (`bipartite_glm10`)
    oof_glm10 = np.zeros(n_tr, dtype=np.float64)
    for f10 in range(10):
        val_m = folds10 == f10
        trn_m = ~val_m
        beta_f = fit_residual_newton_cholesky_f64(X_res_tr[trn_m], y[trn_m], glm_base_tr[trn_m], l2_reg=4500.0)
        oof_glm10[val_m] = glm_base_tr[val_m] + X_res_tr[val_m] @ beta_f

    beta_full = fit_residual_newton_cholesky_f64(X_res_tr, y, glm_base_tr, l2_reg=4500.0)
    test_glm10 = glm_base_te + X_res_te @ beta_full

    auc_glm10 = roc_auc_fast(y, oof_glm10)
    print(f"[{time.time() - t0:5.1f}s] [Model 1 | bipartite_glm10]    10-Fold OOF ROC AUC = {auc_glm10:.6f} (Δ +{auc_glm10 - auc_glm_base:.6f} vs GLM Base)")

    # 2. Build Quantized Feature Matrix for 10-Fold Full-Refit Residual Tree Boosting
    aux_tr = np.column_stack([
        glm_dl_oof,
        v6_glm_oof,
        glm_ohk_oof,
        gb10_oof,
        gbx5_oof,
        v6_lgb_oof,
        gb10_oof - glm_dl_oof,
        v6_lgb_oof - v6_glm_oof,
    ]).astype(np.float32)
    aux_te = np.column_stack([
        glm_dl_test,
        v6_glm_test,
        glm_ohk_test,
        gb10_test,
        gbx5_test,
        v6_lgb_test,
        gb10_test - glm_dl_test,
        v6_lgb_test - v6_glm_test,
    ]).astype(np.float32)

    X_tree_tr = np.hstack([
        bipartite_uid_mat[:n_tr].astype(np.float32),
        kin_mat[:n_tr].astype(np.float32),
        full_df[NUMS + FLAGS].values[:n_tr].astype(np.float32),
        aux_tr,
    ])
    X_tree_te = np.hstack([
        bipartite_uid_mat[n_tr:].astype(np.float32),
        kin_mat[n_tr:].astype(np.float32),
        full_df[NUMS + FLAGS].values[n_tr:].astype(np.float32),
        aux_te,
    ])

    B_tr, B_te = quantize_features_uint8(X_tree_tr, X_tree_te, n_bins=32)

    oof_gb_tree10 = np.zeros(n_tr, dtype=np.float64)
    test_gb_tree10_foldavg = np.zeros(n_te, dtype=np.float64)

    oof_gb_obliv10 = np.zeros(n_tr, dtype=np.float64)
    test_gb_obliv10_foldavg = np.zeros(n_te, dtype=np.float64)

    for f10 in range(10):
        val_m = folds10 == f10
        trn_m = ~val_m

        val_pred_t, te_pred_t = fit_4leaf_goss_gbdt(
            B_tr[trn_m],
            y[trn_m],
            oof_glm10[trn_m],
            [B_tr[val_m], B_te],
            [oof_glm10[val_m], test_glm10],
            n_rounds=40,
            lr=0.018,
            l2_leaf=900.0,
            colsample=0.50,
            n_bins=32,
            seed=42 + f10,
        )
        oof_gb_tree10[val_m] = val_pred_t
        test_gb_tree10_foldavg += te_pred_t / 10.0

        val_pred_o, te_pred_o = fit_oblivious_depth3_goss_booster(
            B_tr[trn_m],
            y[trn_m],
            gbdt_base_tr[trn_m],
            [B_tr[val_m], B_te],
            [gbdt_base_tr[val_m], gbdt_base_te],
            n_rounds=35,
            lr=0.016,
            l2_leaf=1000.0,
            colsample=0.50,
            n_bins=32,
            seed=142 + f10,
        )
        oof_gb_obliv10[val_m] = val_pred_o
        test_gb_obliv10_foldavg += te_pred_o / 10.0

    # 100% Full-Data Refits on all 699,960 training rows
    (test_gb_tree10_refit,) = fit_4leaf_goss_gbdt(
        B_tr,
        y,
        oof_glm10,
        [B_te],
        [test_glm10],
        n_rounds=44,
        lr=0.018,
        l2_leaf=900.0,
        colsample=0.50,
        n_bins=32,
        seed=2026,
    )
    (test_gb_obliv10_refit,) = fit_oblivious_depth3_goss_booster(
        B_tr,
        y,
        gbdt_base_tr,
        [B_te],
        [gbdt_base_te],
        n_rounds=39,
        lr=0.016,
        l2_leaf=1000.0,
        colsample=0.50,
        n_bins=32,
        seed=3026,
    )

    test_gb_tree10 = 0.65 * test_gb_tree10_refit + 0.35 * test_gb_tree10_foldavg
    test_gb_obliv10 = 0.65 * test_gb_obliv10_refit + 0.35 * test_gb_obliv10_foldavg

    auc_tree10 = roc_auc_fast(y, oof_gb_tree10)
    auc_obliv10 = roc_auc_fast(y, oof_gb_obliv10)
    print(f"[{time.time() - t0:5.1f}s] [Model 2 | bipartite_gb_tree10]  10-Fold OOF ROC AUC = {auc_tree10:.6f} (Δ +{auc_tree10 - auc_glm10:.6f} vs GLM10)")
    print(f"[{time.time() - t0:5.1f}s] [Model 3 | bipartite_gb_obliv10] 10-Fold OOF ROC AUC = {auc_obliv10:.6f} (Δ +{auc_obliv10 - auc_gbdt_base:.6f} vs GBDT Base)")

    target_scratches = [scratch_dir]
    if (root.parent.parent / "scratch").exists():
        target_scratches.append(root.parent.parent / "scratch")

    for s_dir in target_scratches:
        np.save(s_dir / "oof_bipartite_glm10.npy", expit(oof_glm10).astype(np.float32))
        np.save(s_dir / "test_bipartite_glm10.npy", expit(test_glm10).astype(np.float32))
        np.save(s_dir / "oof_bipartite_gb_tree10.npy", expit(oof_gb_tree10).astype(np.float32))
        np.save(s_dir / "test_bipartite_gb_tree10.npy", expit(test_gb_tree10).astype(np.float32))
        np.save(s_dir / "oof_bipartite_gb_obliv10.npy", expit(oof_gb_obliv10).astype(np.float32))
        np.save(s_dir / "test_bipartite_gb_obliv10.npy", expit(test_gb_obliv10).astype(np.float32))

    summary = {
        "option": "Option 1: 10-Fold Full-Refit Bipartite GLM-Boost GBDT & Oblivious Trees",
        "auc_pure_glm_base": round(auc_glm_base, 6),
        "auc_bipartite_glm10": round(auc_glm10, 6),
        "auc_bipartite_gb_tree10": round(auc_tree10, 6),
        "auc_multi_gbdt_base": round(auc_gbdt_base, 6),
        "auc_bipartite_gb_obliv10": round(auc_obliv10, 6),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    for s_dir in target_scratches:
        (s_dir / "bipartite_glm_boost_10fold_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("=" * 92)
    print(f"OPTION 1 COMPLETE in {time.time() - t0:.1f}s")
    print("=" * 92)
    return summary


if __name__ == "__main__":
    run_bipartite_glm_boost_10fold()
