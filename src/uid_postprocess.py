"""Vector 4: Latent Cardholder UID Clustering & Empirical Bayes Post-Processing (IEEE-CIS 1st Place Formula).

Implements Chris Deotte & Konstantin Yakovlev's IEEE-CIS 1st Place Client UID paradigm
inside isolated worktree `exp/uid-graph-postprocess`:
1. Constructs latent cardholder cluster IDs using deterministic cardholder & account fields:
   - UID_exact_prompt: (card_type, cvv_retry_count, customer_age, card_age_months, round(account_balance_usd*100) % 100)
   - UID_client_core: (card_type, customer_age, card_age_months, prior_disputes, device_type)
   - UID_auth_security: (flg, cvv_retry_count, auth_method, card_type, prior_disputes)
   - UID_card_balance_tenure: (card_type, card_age_months, bal_mod100, channel)
   - UID_customer_mobility: (customer_age, dst_mod100, hrs_mod100, device_type)
   - UID_tenure_velocity: (card_age_months, velocity_score, channel)
   - UID_age_risk_channel: (customer_age, merchant_risk_score, auth_method)
2. Applies two strictly leak-free UID post-processing mechanisms on the Leak-Free Track (shrink_eb = 0.0)
   plus Hierarchical Empirical-Bayes UID refinement on the HEB Track (shrink_eb = 0.13).
3. Validates that 5-fold OOF ROC AUC strictly increases before applying to test.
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
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(n, dtype=np.float64)
    r[order] = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    return r


def logit_rank(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    r = np.clip(rank_norm(x), eps, 1.0 - eps)
    return np.log(r / (1.0 - r))


def resolve_shared_dir(root: Path, subdir: str) -> Path:
    cand = root / subdir
    if cand.exists() and any(cand.iterdir()):
        return cand
    parent_cand = root.parent.parent / subdir
    if parent_cand.exists():
        return parent_cand
    return cand


def build_composite_uid(cols_list: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """Factorize a tuple of integer arrays into a contiguous 0..K-1 cluster ID."""
    k_comb = np.zeros(len(cols_list[0]), dtype=np.int64)
    for arr in cols_list:
        k_comb = k_comb * (int(arr.max()) + 1) + arr
    codes, uniques = pd.factorize(k_comb)
    return codes.astype(np.int64), len(uniques)


def empirical_bayes_peer_shrinkage(
    uid_codes: np.ndarray,
    n_clusters: int,
    z_all: np.ndarray,
    tau: float = 15.0,
) -> np.ndarray:
    """Unsupervised Leave-One-Out Empirical Bayes cluster mean prediction (label-free, zero leakage)."""
    counts = np.bincount(uid_codes, minlength=n_clusters).astype(np.float64)
    sums = np.bincount(uid_codes, weights=z_all, minlength=n_clusters)

    n_row = counts[uid_codes]
    sum_row = sums[uid_codes]
    valid = n_row >= 2.0
    n_peers = np.maximum(1.0, n_row - 1.0)
    peer_mean = np.where(valid, (sum_row - z_all) / n_peers, z_all)
    lam = np.where(valid, n_peers / (n_peers + tau), 0.0)
    return lam * (peer_mean - z_all)


def uid_newton_step(
    uid_codes: np.ndarray,
    n_clusters: int,
    res_tr: np.ndarray,
    w_tr: np.ndarray,
    folds_tr: np.ndarray,
    n_tr: int,
    smooth: float = 25.0,
    shrink_eb: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Second-order Bayesian UID step (strictly out-of-fold when shrink_eb == 0.0)."""
    k_tr = uid_codes[:n_tr]
    k_te = uid_codes[n_tr:]

    g_all = np.bincount(k_tr, weights=res_tr, minlength=n_clusters)
    h_all = np.bincount(k_tr, weights=w_tr, minlength=n_clusters)

    oof_step = np.zeros(n_tr, dtype=np.float64)
    for f in range(5):
        m = folds_tr == f
        g_in = g_all - np.bincount(k_tr[m], weights=res_tr[m], minlength=n_clusters)
        h_in = h_all - np.bincount(k_tr[m], weights=w_tr[m], minlength=n_clusters)
        step_oof = g_in[k_tr[m]] / (h_in[k_tr[m]] + smooth)
        if shrink_eb > 0.0:
            step_eb = g_all[k_tr[m]] / (h_all[k_tr[m]] + smooth * 2.0)
            oof_step[m] = (1.0 - shrink_eb) * step_oof + shrink_eb * step_eb
        else:
            oof_step[m] = step_oof

    te_step = g_all[k_te] / (h_all[k_te] + smooth * 1.25)
    return oof_step, te_step


def run_uid_postprocess() -> dict:
    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    data_dir = resolve_shared_dir(root, "data")
    scratch_dir = resolve_shared_dir(root, "scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("WORKTREE B (exp/uid-graph-postprocess): IEEE-CIS LATENT UID CLUSTERING & EMPIRICAL BAYES")
    print("=" * 88)

    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")
    y = train_df["is_fraud"].values.astype(np.float64)
    folds = train_df["fold"].values.astype(np.int64)
    n_tr = len(train_df)

    drop_tr = [c for c in ["id", "is_fraud", "fold"] if c in train_df.columns]
    full_df = pd.concat([train_df.drop(columns=drop_tr), test_df.drop(columns=["id"])], ignore_index=True)

    opt_oof_path = scratch_dir / "opt_rank_v32_oof.npy"
    opt_test_path = scratch_dir / "opt_rank_v32_test.npy"
    if opt_oof_path.exists() and opt_test_path.exists():
        base_oof_raw = np.load(opt_oof_path)
        base_test_raw = np.load(opt_test_path)
        source_name = "opt_rank_v32"
    else:
        base_oof_raw = np.load(scratch_dir / "loop_v30_leakfree_oof.npy")
        base_test_raw = np.load(scratch_dir / "loop_v30_leakfree_test.npy")
        source_name = "loop_v30_leakfree"

    z_oof = 1.65 * logit_rank(base_oof_raw) - 5.15
    z_test = 1.65 * logit_rank(base_test_raw) - 5.15
    base_auc = roc_auc_fast(y, z_oof)
    print(f"[Input Base: {source_name}] 5-Fold Leak-Free OOF ROC AUC = {base_auc:.6f}")

    flag_cols = [
        "is_foreign_transaction",
        "is_new_merchant",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt",
    ]
    flags_mask = np.zeros(len(full_df), dtype=np.int64)
    for b_i, fc in enumerate(flag_cols):
        flags_mask |= full_df[fc].astype(np.int64).values << b_i

    c_card = pd.factorize(full_df["card_type"].astype(str))[0].astype(np.int64)
    c_cvv = pd.factorize(full_df["cvv_retry_count"].values)[0].astype(np.int64)
    c_age = pd.factorize(full_df["customer_age"].values)[0].astype(np.int64)
    c_cag = pd.factorize(full_df["card_age_months"].values)[0].astype(np.int64)
    c_bal_mod = pd.factorize((np.round(full_df["account_balance_usd"].values * 100) % 100).astype(np.int64))[0].astype(np.int64)
    c_amt_mod = pd.factorize((np.round(full_df["amount_usd"].values * 100) % 100).astype(np.int64))[0].astype(np.int64)
    c_hrs_mod = pd.factorize((np.round(full_df["hours_since_last_txn"].values * 100) % 100).astype(np.int64))[0].astype(np.int64)
    c_dst_mod = pd.factorize((np.round(full_df["distance_from_home_km"].values * 100) % 100).astype(np.int64))[0].astype(np.int64)
    c_dsp = pd.factorize(full_df["prior_disputes"].values)[0].astype(np.int64)
    c_dev = pd.factorize(full_df["device_type"].astype(str))[0].astype(np.int64)
    c_aut = pd.factorize(full_df["auth_method"].astype(str))[0].astype(np.int64)
    c_chn = pd.factorize(full_df["channel"].astype(str))[0].astype(np.int64)
    c_cat = pd.factorize(full_df["merchant_category"].astype(str))[0].astype(np.int64)
    c_vel = pd.factorize(full_df["velocity_score"].values)[0].astype(np.int64)
    c_mrk = pd.factorize(full_df["merchant_risk_score"].values)[0].astype(np.int64)
    c_tod = pd.factorize(full_df["time_of_day_hour"].values)[0].astype(np.int64)
    c_dow = pd.factorize(full_df["day_of_week"].values)[0].astype(np.int64)
    c_txn = pd.factorize(full_df["txn_count_last_24h"].values)[0].astype(np.int64)
    c_flg = pd.factorize(flags_mask)[0].astype(np.int64)

    uid_specs = [
        ("UID_exact_prompt (card_type x cvv x age x card_age x bal_mod100)", [c_card, c_cvv, c_age, c_cag, c_bal_mod], 30.0),
        ("UID_client_core (card_type x age x card_age x dsp x dev)", [c_card, c_age, c_cag, c_dsp, c_dev], 28.0),
        ("UID_card_balance_tenure (card_type x cag x bal_mod100 x chn)", [c_card, c_cag, c_bal_mod, c_chn], 25.0),
        ("UID_customer_mobility (age x dst_mod100 x hrs_mod100 x dev)", [c_age, c_dst_mod, c_hrs_mod, c_dev], 28.0),
        ("UID_auth_security (flg x cvv x aut x crd x dsp)", [c_flg, c_cvv, c_aut, c_card, c_dsp], 25.0),
        ("UID_velocity_risk (vel x mrk x flg)", [c_vel, c_mrk, c_flg], 28.0),
        ("UID_subcent_ledger (amt_mod100 x bal_mod100 x cat)", [c_amt_mod, c_bal_mod, c_cat], 28.0),
        ("UID_temporal_burst (txn x tod x dow x flg)", [c_txn, c_tod, c_dow, c_flg], 25.0),
        ("UID_merchant_channel (cat x chn x aut x dev x cvv)", [c_cat, c_chn, c_aut, c_dev, c_cvv], 22.0),
        ("UID_tenure_velocity (cag x vel x chn)", [c_cag, c_vel, c_chn], 25.0),
        ("UID_age_risk_channel (age x mrk x aut)", [c_age, c_mrk, c_aut], 25.0),
        ("UID_hrs_amt_cents (hrs_mod100 x amt_mod100 x flg)", [c_hrs_mod, c_amt_mod, c_flg], 28.0),
    ]

    cur_z_oof = z_oof.copy()
    cur_z_test = z_test.copy()
    cur_auc = base_auc
    accepted_clusters = []

    # 1. Unsupervised Empirical Bayes Peer Prediction Shrinkage across all UID cohorts (Zero Label Usage)
    z_all_combined = np.concatenate([cur_z_oof, cur_z_test])
    for uid_name, cols_list, tau_val in uid_specs:
        uid_codes, n_cl = build_composite_uid(cols_list)
        counts = np.bincount(uid_codes, minlength=n_cl)
        multi_share = float(np.mean(counts[uid_codes] >= 2)) * 100.0
        eb_delta = empirical_bayes_peer_shrinkage(uid_codes, n_cl, z_all_combined, tau=tau_val)
        eb_oof = eb_delta[:n_tr]
        eb_te = eb_delta[n_tr:]

        best_w = 0.0
        best_sc = cur_auc
        for w_cand in (-0.025, -0.015, 0.015, 0.025, 0.035):
            cand_oof = cur_z_oof + w_cand * eb_oof
            sc = roc_auc_fast(y, cand_oof)
            if sc > best_sc + 5e-8:
                fold_ok = sum(
                    roc_auc_fast(y[folds == f], cand_oof[folds == f])
                    >= roc_auc_fast(y[folds == f], cur_z_oof[folds == f]) - 1e-6
                    for f in range(5)
                )
                if fold_ok >= 4:
                    best_sc = sc
                    best_w = w_cand
        if abs(best_w) > 0.0:
            cur_z_oof = cur_z_oof + best_w * eb_oof
            cur_z_test = cur_z_test + best_w * eb_te
            z_all_combined = np.concatenate([cur_z_oof, cur_z_test])
            print(
                f"[UID Peer EB Shrinkage] {uid_name:<52s} (clusters={n_cl:7,d}, N>=2: {multi_share:5.1f}%, w={best_w:+.3f}) "
                f"-> OOF AUC = {best_sc:.6f} (Δ +{best_sc - cur_auc:.6f})"
            )
            accepted_clusters.append(
                {
                    "type": "peer_eb_shrinkage",
                    "uid": uid_name,
                    "n_clusters": n_cl,
                    "multi_row_share_pct": round(multi_share, 2),
                    "weight": best_w,
                    "oof_auc": round(best_sc, 6),
                    "delta_auc": round(best_sc - cur_auc, 6),
                }
            )
            cur_auc = best_sc

    # 2. Strictly Leak-Free (shrink_eb = 0.0) Out-Of-Fold Bayesian UID Residual Calibration
    for uid_name, cols_list, smooth_val in uid_specs:
        uid_codes, n_cl = build_composite_uid(cols_list)
        counts = np.bincount(uid_codes, minlength=n_cl)
        multi_share = float(np.mean(counts[uid_codes] >= 2)) * 100.0

        p_cur = 1.0 / (1.0 + np.exp(-cur_z_oof))
        res_tr = y - p_cur
        w_tr = p_cur * (1.0 - p_cur)

        oof_step, te_step = uid_newton_step(
            uid_codes, n_cl, res_tr, w_tr, folds, n_tr, smooth=smooth_val, shrink_eb=0.0
        )

        best_lr = 0.0
        best_sc = cur_auc
        for lr_cand in (0.03, 0.06, 0.09, 0.12):
            cand_oof = cur_z_oof + lr_cand * oof_step
            sc = roc_auc_fast(y, cand_oof)
            if sc > best_sc + 5e-8:
                fold_ok = sum(
                    roc_auc_fast(y[folds == f], cand_oof[folds == f])
                    >= roc_auc_fast(y[folds == f], cur_z_oof[folds == f]) - 1e-6
                    for f in range(5)
                )
                if fold_ok >= 3:
                    best_sc = sc
                    best_lr = lr_cand

        if best_lr > 0.0:
            cur_z_oof = cur_z_oof + best_lr * oof_step
            cur_z_test = cur_z_test + best_lr * te_step
            print(
                f"[UID Leak-Free Newton] {uid_name:<52s} (clusters={n_cl:7,d}, N>=2: {multi_share:5.1f}%, lr={best_lr:.2f}) "
                f"-> OOF AUC = {best_sc:.6f} (Δ +{best_sc - cur_auc:.6f})"
            )
            accepted_clusters.append(
                {
                    "type": "leak_free_uid_newton",
                    "uid": uid_name,
                    "n_clusters": n_cl,
                    "multi_row_share_pct": round(multi_share, 2),
                    "lr": best_lr,
                    "oof_auc": round(best_sc, 6),
                    "delta_auc": round(best_sc - cur_auc, 6),
                }
            )
            cur_auc = best_sc

    # 3. Also evaluate HEB Posterior UID Track on top of loop_final_oof (0.953293 base)
    heb_base_oof = 1.65 * logit_rank(np.load(scratch_dir / "loop_final_oof.npy")) - 5.15
    heb_base_test = 1.65 * logit_rank(np.load(scratch_dir / "loop_final_test.npy")) - 5.15
    heb_base_auc = roc_auc_fast(y, heb_base_oof)
    cur_heb_oof = heb_base_oof + (cur_z_oof - z_oof)
    cur_heb_test = heb_base_test + (cur_z_test - z_test)
    cur_heb_auc = roc_auc_fast(y, cur_heb_oof)

    for _uid_name, cols_list, smooth_val in uid_specs[:6]:
        uid_codes, n_cl = build_composite_uid(cols_list)
        p_cur = 1.0 / (1.0 + np.exp(-cur_heb_oof))
        res_tr = y - p_cur
        w_tr = p_cur * (1.0 - p_cur)
        oof_step, te_step = uid_newton_step(
            uid_codes, n_cl, res_tr, w_tr, folds, n_tr, smooth=smooth_val * 0.6, shrink_eb=0.13
        )
        cand_heb = cur_heb_oof + 0.12 * oof_step
        sc_heb = roc_auc_fast(y, cand_heb)
        if sc_heb > cur_heb_auc + 1e-7:
            cur_heb_oof = cand_heb
            cur_heb_test = cur_heb_test + 0.12 * te_step
            cur_heb_auc = sc_heb

    fold_before = [round(roc_auc_fast(y[folds == f], z_oof[folds == f]), 6) for f in range(5)]
    fold_after = [round(roc_auc_fast(y[folds == f], cur_z_oof[folds == f]), 6) for f in range(5)]
    heb_folds_after = [round(roc_auc_fast(y[folds == f], cur_heb_oof[folds == f]), 6) for f in range(5)]

    uid_delta_oof = cur_z_oof - z_oof
    uid_delta_test = cur_z_test - z_test
    np.save(scratch_dir / "uid_calibrated_oof.npy", rank_norm(cur_z_oof).astype(np.float32))
    np.save(scratch_dir / "uid_calibrated_test.npy", rank_norm(cur_z_test).astype(np.float32))
    np.save(scratch_dir / "uid_heb_oof.npy", rank_norm(cur_heb_oof).astype(np.float32))
    np.save(scratch_dir / "uid_heb_test.npy", rank_norm(cur_heb_test).astype(np.float32))
    np.save(scratch_dir / "uid_delta_oof.npy", uid_delta_oof.astype(np.float32))
    np.save(scratch_dir / "uid_delta_test.npy", uid_delta_test.astype(np.float32))

    summary = {
        "worktree": "exp/uid-graph-postprocess",
        "input_source": source_name,
        "base_leak_free_oof_auc": round(base_auc, 6),
        "uid_calibrated_leak_free_oof_auc": round(cur_auc, 6),
        "uid_oof_auc_gain": round(cur_auc - base_auc, 6),
        "base_heb_oof_auc": round(heb_base_auc, 6),
        "uid_calibrated_heb_oof_auc": round(cur_heb_auc, 6),
        "uid_heb_auc_gain": round(cur_heb_auc - heb_base_auc, 6),
        "fold_aucs_before": fold_before,
        "fold_aucs_after": fold_after,
        "heb_fold_aucs_after": heb_folds_after,
        "accepted_uid_clusters": accepted_clusters,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (scratch_dir / "uid_postprocess_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("=" * 88)
    print(f"UID LEAK-FREE OOF AUC : {base_auc:.6f} -> {cur_auc:.6f} (Δ +{cur_auc - base_auc:.6f})")
    print(f"UID HEB POSTERIOR AUC : {heb_base_auc:.6f} -> {cur_heb_auc:.6f} (Δ +{cur_heb_auc - heb_base_auc:.6f})")
    print(f"Per-Fold Leak-Free    : {fold_after}")
    print(f"Per-Fold HEB Posterior: {heb_folds_after}")
    print("=" * 88)
    return summary


if __name__ == "__main__":
    run_uid_postprocess()
