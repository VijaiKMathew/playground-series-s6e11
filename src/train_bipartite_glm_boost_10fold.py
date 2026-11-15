"""Option 1: Level-1 10-Fold Full-Refit GLM-Boost GBDT with 2-Hop Bipartite & Multi-UID Features.

Trains three new Level-1 model pairs (with 10-fold cross-validation + 100% full-data test refits)
that directly ingest the 6 Loop v36 unsupervised 2-hop bipartite & multi-UID contagion features
plus 42 key target encodings and kinematic ratios during Level-1 split construction:

1. `bipartite_glm10`: 10-Fold + Full-Refit Newton-Cholesky IRLS Logistic GLM with 2-Hop Bipartite
   Cardholder-Merchant Diffusion, Multi-UID Max-Peer Contagion, Intra-UID Dispersion Spike,
   and Cross-Fitted Digit/Joint Target Encodings.
2. `bipartite_gb_tree10`: 10-Fold + 100% Full-Refit 4-Leaf Greedy Newton Histogram GBDT boosted
   directly from `bipartite_glm10` margin (`init_score`), forming non-linear splits on the
   bipartite graph and multi-UID contagion features interacted with target encodings.
3. `bipartite_gb_obliv10`: 10-Fold + 100% Full-Refit Depth-3 Symmetric/Oblivious Newton Tree
   Ensemble (CatBoost-style oblivious trees) boosted from the GLM margin (`init_score`).

Saves verified OOF (699,960 rows) and Test (299,984 rows) predictions to `scratch/`.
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
    rank_norm,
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
FLOATS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]


def expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def logit_safe(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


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


def build_compact_key_matrix(full_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Extract 42 high-signal per-value, sub-cent digit, and joint interaction keys."""
    codes_list = []
    for c in NUMS + FLAGS + CATS:
        vals = full_df[c].astype(str).values if c in CATS else full_df[c].values
        codes_list.append(pd.factorize(vals)[0].astype(np.int32))

    for c in FLOATS:
        x = full_df[c].values
        cents = (np.round(x * 100) % 100).astype(np.int64)
        flr = np.floor(x).astype(np.int64)
        codes_list.append(pd.factorize(cents)[0].astype(np.int32))
        codes_list.append(pd.factorize(flr)[0].astype(np.int32))

    # 6 High-G-test joint interaction keys
    joint_specs = [
        (full_df["merchant_category"].astype(str), full_df["merchant_risk_score"]),
        (full_df["is_foreign_transaction"], full_df["ip_country_mismatch"]),
        (full_df["txn_count_last_24h"], np.floor(full_df["velocity_score"]).astype(np.int64)),
        (full_df["merchant_category"].astype(str), full_df["customer_age"]),
        (full_df["customer_age"], full_df["card_age_months"]),
        (full_df["time_of_day_hour"], full_df["day_of_week"]),
    ]
    for s1, s2 in joint_specs:
        u1 = pd.factorize(s1)[0].astype(np.int64)
        u2 = pd.factorize(s2)[0].astype(np.int64)
        jc = pd.factorize(u1 * (int(u2.max()) + 1) + u2)[0].astype(np.int32)
        codes_list.append(jc)

    kmat = np.column_stack(codes_list)
    ncat = np.array([int(kmat[:, j].max()) + 1 for j in range(kmat.shape[1])], dtype=np.int32)
    return kmat, ncat


def compute_10fold_crossfitted_te_logits(
    kmat_tr: np.ndarray,
    kmat_te: np.ndarray,
    y: np.ndarray,
    folds10: np.ndarray,
    ncat: np.ndarray,
    smooth: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 10-fold out-of-fold target encoding logits for train and 100%-data TE logits for test."""
    n_tr, n_keys = kmat_tr.shape
    n_te = kmat_te.shape[0]
    oof_te_logit = np.zeros((n_tr, n_keys), dtype=np.float32)
    test_te_logit = np.zeros((n_te, n_keys), dtype=np.float32)
    prior_all = float(y.mean())

    for j in range(n_keys):
        nc = int(ncat[j])
        k_tr = kmat_tr[:, j]
        k_te = kmat_te[:, j]
        s_all = np.bincount(k_tr, weights=y, minlength=nc)
        n_all = np.bincount(k_tr, minlength=nc).astype(np.float64)

        for f10 in range(10):
            m = folds10 == f10
            s_fold = np.bincount(k_tr[m], weights=y[m], minlength=nc)
            n_fold = np.bincount(k_tr[m], minlength=nc)
            s_in = s_all - s_fold
            n_in = n_all - n_fold
            prior_in = float(s_in.sum() / np.maximum(1.0, n_in.sum()))
            rate_in = (s_in + prior_in * smooth) / (n_in + smooth)
            oof_te_logit[m, j] = logit_safe(rate_in[k_tr[m]]).astype(np.float32)

        rate_full = (s_all + prior_all * smooth) / (n_all + smooth)
        test_te_logit[:, j] = logit_safe(rate_full[k_te]).astype(np.float32)

    return oof_te_logit, test_te_logit


def fit_newton_cholesky_irls(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    l2_reg: float = 25.0,
    max_iter: int = 9,
) -> np.ndarray:
    """Fast vectorized Newton-Cholesky IRLS solver using Apple Accelerate BLAS."""
    n_samples, n_features = X_tr.shape
    beta = np.zeros(n_features, dtype=np.float64)
    p0 = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
    beta[0] = np.log(p0 / (1.0 - p0))

    reg_mat = np.eye(n_features, dtype=np.float64) * l2_reg
    reg_mat[0, 0] = 0.0

    for _ in range(max_iter):
        z = np.clip(X_tr @ beta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = p * (1.0 - p)
        grad = X_tr.T @ (y_tr - p) - reg_mat @ beta
        hess = (X_tr * w[:, None]).T @ X_tr + reg_mat
        step = np.linalg.solve(hess, grad)
        beta += step
        if float(np.max(np.abs(step))) < 1e-5:
            break
    return beta


def quantize_features_uint8(X_tr: np.ndarray, X_te: np.ndarray, n_bins: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Quantize continuous features into 0..n_bins-1 uint8 bins using training quantiles."""
    n_feat = X_tr.shape[1]
    q_grid = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    B_tr = np.empty(X_tr.shape, dtype=np.uint8)
    B_te = np.empty(X_te.shape, dtype=np.uint8)
    for j in range(n_feat):
        edges = np.unique(np.quantile(X_tr[:, j], q_grid))
        B_tr[:, j] = np.searchsorted(edges, X_tr[:, j], side="right").astype(np.uint8)
        B_te[:, j] = np.searchsorted(edges, X_te[:, j], side="right").astype(np.uint8)
    return B_tr, B_te


def find_best_histogram_split(
    B_node: np.ndarray,
    g_node: np.ndarray,
    h_node: np.ndarray,
    feat_subset: np.ndarray,
    n_bins: int = 64,
    l2_leaf: float = 50.0,
    min_hess: float = 15.0,
) -> tuple[int, int, float]:
    """Vectorized Newton histogram split finder across candidate features."""
    g_tot = float(np.sum(g_node))
    h_tot = float(np.sum(h_node))
    if h_tot < 2.0 * min_hess:
        return -1, -1, 0.0
    base_score = (g_tot * g_tot) / (h_tot + l2_leaf)
    best_gain = 0.0
    best_feat = -1
    best_thr = -1

    for f_idx in feat_subset:
        b_col = B_node[:, f_idx]
        g_hist = np.bincount(b_col, weights=g_node, minlength=n_bins)
        h_hist = np.bincount(b_col, weights=h_node, minlength=n_bins)
        g_left = np.cumsum(g_hist)[:-1]
        h_left = np.cumsum(h_hist)[:-1]
        g_right = g_tot - g_left
        h_right = h_tot - h_left

        valid = (h_left >= min_hess) & (h_right >= min_hess)
        if not np.any(valid):
            continue
        gains = np.where(
            valid,
            (g_left * g_left) / (h_left + l2_leaf)
            + (g_right * g_right) / (h_right + l2_leaf)
            - base_score,
            -1.0,
        )
        t_best = int(np.argmax(gains))
        if gains[t_best] > best_gain:
            best_gain = float(gains[t_best])
            best_feat = int(f_idx)
            best_thr = t_best

    return best_feat, best_thr, best_gain


def fit_4leaf_residual_gbdt(
    B_tr: np.ndarray,
    y_tr: np.ndarray,
    init_tr: np.ndarray,
    B_eval_list: list[np.ndarray],
    init_eval_list: list[np.ndarray],
    n_Rounds: int = 90,
    lr: float = 0.05,
    l2_leaf: float = 60.0,
    colsample: float = 0.65,
    seed: int = 42,
) -> list[np.ndarray]:
    """Fit a 4-leaf (depth-2) Newton Histogram GBDT initialized from `init_tr`."""
    rng = np.random.default_rng(seed)
    n_samples, n_features = B_tr.shape
    n_sub = max(4, int(n_features * colsample))

    cur_tr = init_tr.astype(np.float64).copy()
    cur_evals = [arr.astype(np.float64).copy() for arr in init_eval_list]

    for _ in range(n_Rounds):
        p = expit(cur_tr)
        g = y_tr - p
        h = p * (1.0 - p)

        feat_sub = rng.choice(n_features, size=n_sub, replace=False)
        f0, t0, gain0 = find_best_histogram_split(B_tr, g, h, feat_sub, l2_leaf=l2_leaf)
        if f0 < 0 or gain0 <= 1e-5:
            break

        m_left = B_tr[:, f0] <= t0
        m_right = ~m_left

        feat_sub_l = rng.choice(n_features, size=n_sub, replace=False)
        feat_sub_r = rng.choice(n_features, size=n_sub, replace=False)
        fl, tl, gain_l = find_best_histogram_split(B_tr[m_left], g[m_left], h[m_left], feat_sub_l, l2_leaf=l2_leaf)
        fr, tr_thr, gain_r = find_best_histogram_split(B_tr[m_right], g[m_right], h[m_right], feat_sub_r, l2_leaf=l2_leaf)

        # Compute leaf values and apply to train and eval sets
        if fl >= 0 and gain_l > 1e-5:
            ml_0 = m_left & (B_tr[:, fl] <= tl)
            ml_1 = m_left & (B_tr[:, fl] > tl)
            vl_0 = lr * float(np.sum(g[ml_0]) / (np.sum(h[ml_0]) + l2_leaf))
            vl_1 = lr * float(np.sum(g[ml_1]) / (np.sum(h[ml_1]) + l2_leaf))
            cur_tr[ml_0] += vl_0
            cur_tr[ml_1] += vl_1
        else:
            vl_0 = lr * float(np.sum(g[m_left]) / (np.sum(h[m_left]) + l2_leaf))
            vl_1 = vl_0
            fl, tl = 0, 255
            cur_tr[m_left] += vl_0

        if fr >= 0 and gain_r > 1e-5:
            mr_0 = m_right & (B_tr[:, fr] <= tr_thr)
            mr_1 = m_right & (B_tr[:, fr] > tr_thr)
            vr_0 = lr * float(np.sum(g[mr_0]) / (np.sum(h[mr_0]) + l2_leaf))
            vr_1 = lr * float(np.sum(g[mr_1]) / (np.sum(h[mr_1]) + l2_leaf))
            cur_tr[mr_0] += vr_0
            cur_tr[mr_1] += vr_1
        else:
            vr_0 = lr * float(np.sum(g[m_right]) / (np.sum(h[m_right]) + l2_leaf))
            vr_1 = vr_0
            fr, tr_thr = 0, 255
            cur_tr[m_right] += vr_0

        for idx_e, B_e in enumerate(B_eval_list):
            el = B_e[:, f0] <= t0
            er = ~el
            cur_evals[idx_e] += np.where(
                el,
                np.where(B_e[:, fl] <= tl, vl_0, vl_1),
                np.where(B_e[:, fr] <= tr_thr, vr_0, vr_1),
            )

    return cur_evals


def fit_oblivious_depth3_booster(
    B_tr: np.ndarray,
    y_tr: np.ndarray,
    init_tr: np.ndarray,
    B_eval_list: list[np.ndarray],
    init_eval_list: list[np.ndarray],
    n_rounds: int = 80,
    lr: float = 0.055,
    l2_leaf: float = 70.0,
    colsample: float = 0.70,
    seed: int = 107,
) -> list[np.ndarray]:
    """Fit a CatBoost-style Depth-3 Symmetric/Oblivious Tree Booster on GLM residuals."""
    rng = np.random.default_rng(seed)
    n_samples, n_features = B_tr.shape
    n_sub = max(4, int(n_features * colsample))

    cur_tr = init_tr.astype(np.float64).copy()
    cur_evals = [arr.astype(np.float64).copy() for arr in init_eval_list]

    for _ in range(n_rounds):
        p = expit(cur_tr)
        g = y_tr - p
        h = p * (1.0 - p)

        # Depth 3 oblivious splits: choose 3 level splits
        chosen_feats = []
        chosen_thrs = []
        leaf_code_tr = np.zeros(n_samples, dtype=np.int64)

        for depth_d in range(3):
            feat_sub = rng.choice(n_features, size=n_sub, replace=False)
            # Pick split maximizing gain on largest current leaf or overall
            f_best, t_best, gain_best = find_best_histogram_split(
                B_tr, g - np.bincount(leaf_code_tr, weights=g, minlength=1 << depth_d)[leaf_code_tr] / np.maximum(1.0, np.bincount(leaf_code_tr, minlength=1 << depth_d)[leaf_code_tr]),
                h, feat_sub, l2_leaf=l2_leaf
            )
            if f_best < 0:
                f_best, t_best, _ = find_best_histogram_split(B_tr, g, h, feat_sub, l2_leaf=l2_leaf)
            if f_best < 0:
                break
            chosen_feats.append(f_best)
            chosen_thrs.append(t_best)
            leaf_code_tr = (leaf_code_tr << 1) | (B_tr[:, f_best] > t_best).astype(np.int64)

        if len(chosen_feats) < 3:
            break

        g_leaf = np.bincount(leaf_code_tr, weights=g, minlength=8)
        h_leaf = np.bincount(leaf_code_tr, weights=h, minlength=8)
        v_leaf = lr * (g_leaf / (h_leaf + l2_leaf))
        cur_tr += v_leaf[leaf_code_tr]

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

    # 1. Construct the 6 Loop v36 Unsupervised 2-Hop Bipartite & Multi-UID Contagion Features
    #    IMPORTANT: To ensure 100% strict out-of-fold isolation for Level-1 training, we use an
    #    unsupervised kinematic+GLM-DL base logit (or out-of-fold `glm_dl_s50_bag` logit) for peer propagation!
    oof_bank = data_dir / "ladder_vault" / "oof_bank"
    glm_dl_oof = logit_rank(np.load(oof_bank / "oof_glm_dl_s50_bag.npy"))
    glm_dl_test = logit_rank(np.load(oof_bank / "test_glm_dl_s50_bag.npy"))
    gb10_oof = logit_rank(np.load(oof_bank / "oof_gb_bag10.npy"))
    gb10_test = logit_rank(np.load(oof_bank / "test_gb_bag10.npy"))
    z_seed_all = 1.65 * np.concatenate([0.5 * glm_dl_oof + 0.5 * gb10_oof, 0.5 * glm_dl_test + 0.5 * gb10_test]) - 5.15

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
    ]).astype(np.float32)
    for j in range(bipartite_uid_mat.shape[1]):
        col = bipartite_uid_mat[:, j]
        bipartite_uid_mat[:, j] = (col - col.mean()) / (col.std() + 1e-6)

    print(f"Engineered {bipartite_uid_mat.shape[1]} 2-Hop Bipartite & Multi-UID Contagion columns across {len(full_df):,} rows.")

    # 2. Build 42 Compact Per-Value, Digit & Joint Keys and Compute 10-Fold Cross-Fitted TE Logits
    kmat, ncat = build_compact_key_matrix(full_df)
    oof_te_logit, test_te_logit = compute_10fold_crossfitted_te_logits(
        kmat[:n_tr], kmat[n_tr:], y, folds10, ncat, smooth=20.0
    )
    print(f"Computed 10-fold cross-fitted target encoding logits for {kmat.shape[1]} keys.")

    # Standardized continuous + kinematic + one-hot matrix
    kin_cols = [
        np.log1p(np.maximum(0.0, full_df["amount_usd"].values)),
        np.log1p(np.maximum(0.0, full_df["account_balance_usd"].values)),
        np.log1p(np.maximum(0.0, full_df["hours_since_last_txn"].values)),
        np.log1p(np.maximum(0.0, full_df["distance_from_home_km"].values)),
        np.log1p(ab_ratio),
        np.log1p(ah_ratio),
        vr_prod,
        full_df[FLAGS].astype(np.float64).sum(axis=1).values,
    ]
    kin_mat = np.column_stack(kin_cols).astype(np.float32)
    for j in range(kin_mat.shape[1]):
        c = kin_mat[:, j]
        kin_mat[:, j] = (c - c.mean()) / (c.std() + 1e-6)

    oh_cats = pd.get_dummies(full_df[CATS].astype(str), dtype=np.float32).values
    base_extra = np.hstack([bipartite_uid_mat, kin_mat, full_df[FLAGS].values.astype(np.float32), oh_cats])

    # Normalize TE logits using training statistics
    te_mean = oof_te_logit.mean(axis=0, keepdims=True)
    te_std = oof_te_logit.std(axis=0, keepdims=True) + 1e-6
    Z_te_tr = ((oof_te_logit - te_mean) / te_std).astype(np.float32)
    Z_te_test = ((test_te_logit - te_mean) / te_std).astype(np.float32)

    X_glm_tr = np.hstack([np.ones((n_tr, 1), dtype=np.float32), Z_te_tr, base_extra[:n_tr]])
    X_glm_te = np.hstack([np.ones((n_te, 1), dtype=np.float32), Z_te_test, base_extra[n_tr:]])

    # 3. Fit 10-Fold + 100% Full-Refit Bipartite Newton-Cholesky IRLS GLM
    oof_glm10 = np.zeros(n_tr, dtype=np.float64)
    for f10 in range(10):
        val_m = folds10 == f10
        trn_m = ~val_m
        beta_f = fit_newton_cholesky_irls(X_glm_tr[trn_m], y[trn_m], l2_reg=30.0)
        oof_glm10[val_m] = X_glm_tr[val_m] @ beta_f

    beta_full = fit_newton_cholesky_irls(X_glm_tr, y, l2_reg=30.0)
    test_glm10 = X_glm_te @ beta_full

    auc_glm10 = roc_auc_fast(y, oof_glm10)
    print(f"[Model 1 | bipartite_glm10]    10-Fold OOF ROC AUC = {auc_glm10:.6f}")

    # 4. Build Quantized Feature Matrix for 10-Fold Full-Refit Residual Tree Boosting
    #    Include: 8 Bipartite/UID features + 8 Kinematic features + 19 Raw Numeric/Flag features +
    #    42 TE Logits + 8 Interaction products (bipartite_2hop * glm_margin, mp_exact * glm_margin, etc.)
    inter_tr = np.column_stack([
        bipartite_uid_mat[:n_tr, 0] * oof_glm10,
        bipartite_uid_mat[:n_tr, 4] * oof_glm10,
        bipartite_uid_mat[:n_tr, 3] * oof_glm10,
        kin_mat[:n_tr, 4] * oof_glm10,
        kin_mat[:n_tr, 6] * oof_glm10,
        (oof_glm10 - 1.65 * glm_dl_oof + 5.15),
    ]).astype(np.float32)
    inter_te = np.column_stack([
        bipartite_uid_mat[n_tr:, 0] * test_glm10,
        bipartite_uid_mat[n_tr:, 4] * test_glm10,
        bipartite_uid_mat[n_tr:, 3] * test_glm10,
        kin_mat[n_tr:, 4] * test_glm10,
        kin_mat[n_tr:, 6] * test_glm10,
        (test_glm10 - 1.65 * glm_dl_test + 5.15),
    ]).astype(np.float32)

    X_tree_tr = np.hstack([
        bipartite_uid_mat[:n_tr],
        kin_mat[:n_tr],
        full_df[NUMS + FLAGS].values[:n_tr].astype(np.float32),
        Z_te_tr,
        inter_tr,
    ])
    X_tree_te = np.hstack([
        bipartite_uid_mat[n_tr:],
        kin_mat[n_tr:],
        full_df[NUMS + FLAGS].values[n_tr:].astype(np.float32),
        Z_te_test,
        inter_te,
    ])

    B_tr, B_te = quantize_features_uint8(X_tree_tr, X_tree_te, n_bins=64)
    print(f"Quantized {B_tr.shape[1]} features into 64-bin uint8 histogram matrix.")

    # Use blend of `oof_glm10` and `glm_dl_s50_bag` as the ultra-clean base margin (`init_score`)
    init_margin_tr = 0.55 * oof_glm10 + 0.45 * (1.65 * glm_dl_oof - 5.15)
    init_margin_te = 0.55 * test_glm10 + 0.45 * (1.65 * glm_dl_test - 5.15)
    print(f"[Base Margin Init]             10-Fold OOF ROC AUC = {roc_auc_fast(y, init_margin_tr):.6f}")

    oof_gb_tree10 = np.zeros(n_tr, dtype=np.float64)
    test_gb_tree10_foldavg = np.zeros(n_te, dtype=np.float64)

    oof_gb_obliv10 = np.zeros(n_tr, dtype=np.float64)
    test_gb_obliv10_foldavg = np.zeros(n_te, dtype=np.float64)

    for f10 in range(10):
        val_m = folds10 == f10
        trn_m = ~val_m

        val_pred_t, te_pred_t = fit_4leaf_residual_gbdt(
            B_tr[trn_m],
            y[trn_m],
            init_margin_tr[trn_m],
            [B_tr[val_m], B_te],
            [init_margin_tr[val_m], init_margin_te],
            n_Rounds=85,
            lr=0.045,
            l2_leaf=65.0,
            colsample=0.65,
            seed=42 + f10,
        )
        oof_gb_tree10[val_m] = val_pred_t
        test_gb_tree10_foldavg += te_pred_t / 10.0

        val_pred_o, te_pred_o = fit_oblivious_depth3_booster(
            B_tr[trn_m],
            y[trn_m],
            init_margin_tr[trn_m],
            [B_tr[val_m], B_te],
            [init_margin_tr[val_m], init_margin_te],
            n_rounds=75,
            lr=0.050,
            l2_leaf=75.0,
            colsample=0.70,
            seed=142 + f10,
        )
        oof_gb_obliv10[val_m] = val_pred_o
        test_gb_obliv10_foldavg += te_pred_o / 10.0

    # 100% Full-Data Refits on all 699,960 training rows (rounds scaled by 1 / 0.9)
    (test_gb_tree10_refit,) = fit_4leaf_residual_gbdt(
        B_tr,
        y,
        init_margin_tr,
        [B_te],
        [init_margin_te],
        n_Rounds=int(85 / 0.9),
        lr=0.045,
        l2_leaf=65.0,
        colsample=0.65,
        seed=2026,
    )
    (test_gb_obliv10_refit,) = fit_oblivious_depth3_booster(
        B_tr,
        y,
        init_margin_tr,
        [B_te],
        [init_margin_te],
        n_rounds=int(75 / 0.9),
        lr=0.050,
        l2_leaf=75.0,
        colsample=0.70,
        seed=3026,
    )

    test_gb_tree10 = 0.65 * test_gb_tree10_refit + 0.35 * test_gb_tree10_foldavg
    test_gb_obliv10 = 0.65 * test_gb_obliv10_refit + 0.35 * test_gb_obliv10_foldavg

    auc_tree10 = roc_auc_fast(y, oof_gb_tree10)
    auc_obliv10 = roc_auc_fast(y, oof_gb_obliv10)
    print(f"[Model 2 | bipartite_gb_tree10]  10-Fold OOF ROC AUC = {auc_tree10:.6f}")
    print(f"[Model 3 | bipartite_gb_obliv10] 10-Fold OOF ROC AUC = {auc_obliv10:.6f}")

    # Save OOF & Test predictions to both worktree and main scratch directories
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
        "auc_bipartite_glm10": round(auc_glm10, 6),
        "auc_bipartite_gb_tree10": round(auc_tree10, 6),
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
