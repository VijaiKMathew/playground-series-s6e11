#!/usr/bin/env python3
"""Phase 1 & Phase 2: Reverse-Engineering Audit, Collinearity Diagnosis, and Forensic Error Profiling.

Runs in pure NumPy + Pandas (zero external ML dependencies required).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
# Resolve shared data/scratch/submissions whether running in main repo or inside .worktrees/<name>
SHARED_ROOT = REPO_ROOT.parents[1] if REPO_ROOT.parent.name == ".worktrees" else REPO_ROOT


def rankdata_avg(x: np.ndarray) -> np.ndarray:
    """Fast vectorized average-tie ranking (1-based)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sx = x[order]
    # Find tie boundaries
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = sx[1:] != sx[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    # Average 1-based rank for each tie group: (start + 1 + end) / 2
    avg_ranks = 0.5 * (starts + 1 + ends)
    counts = ends - starts
    ranks[order] = np.repeat(avg_ranks, counts)
    return ranks


def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC AUC using average-tie Mann-Whitney U statistic."""
    y = np.asarray(y_true, dtype=np.int8)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata_avg(y_score)
    sum_pos = r[y == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def log_loss_fast(y_true: np.ndarray, p: np.ndarray) -> float:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))


def spearman_matrix(mat: np.ndarray) -> np.ndarray:
    """Compute exact pairwise Spearman rank correlation matrix for columns of mat (N x K)."""
    n, k = mat.shape
    ranked = np.empty((n, k), dtype=np.float64)
    for j in range(k):
        r = rankdata_avg(mat[:, j])
        r -= r.mean()
        norm = np.linalg.norm(r)
        ranked[:, j] = r / (norm if norm > 0 else 1.0)
    corr = ranked.T @ ranked
    np.clip(corr, -1.0, 1.0, out=corr)
    return corr


def load_sub(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    col = [c for c in df.columns if c != "id"][0]
    return df[col].to_numpy(dtype=np.float64)


def main() -> None:
    print("=" * 78)
    print("PHASE 1: SCORE & BOTTLENECK DIAGNOSIS (COLLINEARITY / SPEARMAN RHO)")
    print("=" * 78)

    sub_candidates = {
        "champ_v4_board_095487": SHARED_ROOT / "submissions/submission_frontier_v4_board_095487.csv",
        "step_f_095489": SHARED_ROOT / "submissions/submission_frontier_step_f_095489.csv",
        "multiparadigm_apex": SHARED_ROOT / "submissions/submission_frontier_multiparadigm_apex.csv",
        "track_b_pure_cv_v45": SHARED_ROOT / "submissions/submission_pure_cv_honest_anchor.csv",
        "loop_v46_public": SHARED_ROOT / "submissions/submission_loop_v46_public_top10.csv",
        "loop_v46_private": SHARED_ROOT / "submissions/submission_loop_v46_private_top10.csv",
        "loop_v45_public": SHARED_ROOT / "submissions/submission_loop_v45_public_top10.csv",
        "cand5_095423": SHARED_ROOT / "scratch/cand5_neural_weight_018.csv",
        "realmlp_pytabkit_v15": SHARED_ROOT / "data/external/asteriospanoras_board_files/yekenot_realmlp_pytabkit_v15_submission.csv",
        "realmlp_pytorch_v28": SHARED_ROOT / "data/external/asteriospanoras_board_files/yekenot_realmlp_pytorch_v28_submission.csv",
        "busyaprime_tabm": SHARED_ROOT / "data/external/asteriospanoras_board_files/busyaprime_v_tabm_submission.csv",
        "boardmodel_v3": SHARED_ROOT / "data/external/asteriospanoras_board_files/goodpjw2008_boardmodel_v3_submission.csv",
    }

    names = []
    vecs = []
    sub_stats = {}
    for name, path in sub_candidates.items():
        if path.exists():
            arr = load_sub(path)
            names.append(name)
            vecs.append(arr)
            sub_stats[name] = {
                "path": str(path.relative_to(SHARED_ROOT)),
                "n": int(arr.size),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "p99": float(np.quantile(arr, 0.99)),
            }
        else:
            print(f"  [SKIP] Missing: {path}")

    mat = np.column_stack(vecs)
    rho = spearman_matrix(mat)
    rho_df = pd.DataFrame(rho, index=names, columns=names)
    print("\nPairwise Spearman Rank Correlation (Test Submissions):")
    print(rho_df.round(5).to_string())

    redundant_pairs = []
    diverse_pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            val = float(rho[i, j])
            rec = {"a": names[i], "b": names[j], "spearman_rho": round(val, 6)}
            if val > 0.99:
                redundant_pairs.append(rec)
            else:
                diverse_pairs.append(rec)

    print(f"\nCollinearity check: {len(redundant_pairs)} pairs with rho > 0.99 | {len(diverse_pairs)} orthogonal pairs (rho <= 0.99)")
    print("Top orthogonal pairs (lowest rho):")
    for rec in sorted(diverse_pairs, key=lambda r: r["spearman_rho"])[:10]:
        print(f"  {rec['a']:24s} vs {rec['b']:24s}: rho = {rec['spearman_rho']:.6f}")

    # Load train ground truth + OOF models across paradigms
    print("\n" + "=" * 78)
    print("PHASE 2: FORENSIC ERROR & ATTRIBUTION PROFILING (OOF VALIDATION)")
    print("=" * 78)

    train_df = pd.read_csv(SHARED_ROOT / "data/competition/train.csv")
    y = train_df["is_fraud"].to_numpy(dtype=np.int8)
    n_train = len(y)
    print(f"Loaded train.csv: {n_train:,} rows, fraud rate = {y.mean():.5f} ({int(y.sum()):,} positives)")

    oof_dict: dict[str, np.ndarray] = {}
    local_oofs = {
        "loop_v46_leakfree": SHARED_ROOT / "scratch/loop_v46_leakfree_oof.npy",
        "loop_v46_heb": SHARED_ROOT / "scratch/loop_v46_heb_oof.npy",
        "loop_v45_leakfree": SHARED_ROOT / "scratch/loop_v45_leakfree_oof.npy",
        "catb_rea_margin10": SHARED_ROOT / "scratch/oof_catboost_rea_obliv10_margin.npy",
        "boost_rea_catb_hyb10": SHARED_ROOT / "scratch/oof_boost_rea_catb_hybrid10.npy",
        "forensics_lgbm": SHARED_ROOT / "scratch/forensics_lgbm_oof.npy",
    }
    for k, p in local_oofs.items():
        if p.exists():
            arr = np.load(p).astype(np.float64).ravel()
            if arr.size == n_train:
                oof_dict[k] = arr

    # Load busyaprime 52-member multi-paradigm OOF bank + TabM
    bp_dir = SHARED_ROOT / "data/external/busyaprime_33_members"
    manifest = pd.read_csv(bp_dir / "manifest.csv")
    bp_oof = np.load(bp_dir / "oof.npy", mmap_mode="r")
    tabm_oof = np.load(bp_dir / "tabm_oof.npy").astype(np.float64).ravel()
    oof_dict["ext_tabm_standalone"] = tabm_oof

    # Aggregate busyaprime OOFs by model family (rank-averaged)
    fam_groups = {}
    for idx, row in manifest.iterrows():
        fam = str(row["family"])
        fam_groups.setdefault(fam, []).append(int(idx))

    for fam, idxs in fam_groups.items():
        acc = np.zeros(n_train, dtype=np.float64)
        for idx in idxs:
            r = rankdata_avg(np.asarray(bp_oof[:, idx], dtype=np.float64))
            acc += (r - 0.5) / n_train
        acc /= len(idxs)
        key = "ext_fam_" + fam.lower().replace(" ", "_").replace("-", "_")
        oof_dict[key] = acc

    oof_metrics = {}
    oof_names = list(oof_dict.keys())
    oof_mat = np.column_stack([oof_dict[k] for k in oof_names])
    oof_rho = spearman_matrix(oof_mat)

    print("\nOOF ROC AUC by Model / Paradigm:")
    for k in oof_names:
        auc = roc_auc_fast(y, oof_dict[k])
        ll = log_loss_fast(y, oof_dict[k]) if (oof_dict[k].min() >= 0 and oof_dict[k].max() <= 1) else float("nan")
        oof_metrics[k] = {"oof_auc": round(auc, 6), "log_loss": round(ll, 6) if not math.isnan(ll) else None}
        print(f"  {k:28s}: OOF AUC = {auc:.6f} | LogLoss = {ll:.5f}")

    oof_rho_df = pd.DataFrame(oof_rho, index=oof_names, columns=oof_names)
    print("\nOOF Cross-Paradigm Spearman Correlation (Anchor vs Families):")
    anchor_key = "loop_v46_leakfree"
    for k in oof_names:
        if k != anchor_key:
            print(f"  {anchor_key} vs {k:28s}: rho = {oof_rho_df.loc[anchor_key, k]:.6f}")

    # Forensic error profiling on leak-free anchor (`loop_v46_leakfree`)
    anchor_p = oof_dict[anchor_key]
    anchor_rank = (rankdata_avg(anchor_p) - 0.5) / n_train

    # Define Extreme False Positives (y=0, top 0.5% risk) and Extreme False Negatives (y=1, bottom 15% of fraud ranks)
    fp_thresh = float(np.quantile(anchor_rank[y == 0], 0.995))
    fn_thresh = float(np.quantile(anchor_rank[y == 1], 0.15))
    mask_fp = (y == 0) & (anchor_rank >= fp_thresh)
    mask_fn = (y == 1) & (anchor_rank <= fn_thresh)
    mask_tp = (y == 1) & (anchor_rank > fn_thresh)
    mask_tn = (y == 0) & (anchor_rank < fp_thresh)

    print(f"\nError Cohort Sizes: Extreme FP = {int(mask_fp.sum()):,} | Extreme FN = {int(mask_fn.sum()):,} | TP = {int(mask_tp.sum()):,} | TN = {int(mask_tn.sum()):,}")

    # Global feature attribution (univariate AUC + correlation with anchor prediction & residual error)
    num_cols = [c for c in train_df.columns if c not in ("id", "is_fraud") and pd.api.types.is_numeric_dtype(train_df[c])]
    cat_cols = [c for c in train_df.columns if c not in ("id", "is_fraud") and not pd.api.types.is_numeric_dtype(train_df[c])]

    err_residual = y.astype(np.float64) - np.clip(anchor_p, 1e-6, 1 - 1e-6)
    global_drivers = []
    for col in num_cols:
        vals = train_df[col].to_numpy(dtype=np.float64)
        vals_clean = np.nan_to_num(vals, nan=np.nanmedian(vals))
        u_auc = roc_auc_fast(y, vals_clean)
        u_auc_dir = max(u_auc, 1.0 - u_auc)
        fp_mean = float(vals_clean[mask_fp].mean())
        tn_mean = float(vals_clean[mask_tn].mean())
        fn_mean = float(vals_clean[mask_fn].mean())
        tp_mean = float(vals_clean[mask_tp].mean())
        std_all = float(vals_clean.std()) + 1e-9
        fp_zshift = (fp_mean - tn_mean) / std_all
        fn_zshift = (fn_mean - tp_mean) / std_all
        res_corr = float(np.corrcoef(vals_clean, err_residual)[0, 1])
        global_drivers.append({
            "feature": col,
            "univariate_auc": round(u_auc_dir, 5),
            "direction": "+" if u_auc >= 0.5 else "-",
            "fp_vs_tn_zshift": round(fp_zshift, 3),
            "fn_vs_tp_zshift": round(fn_zshift, 3),
            "residual_corr": round(res_corr, 5),
            "fp_mean": round(fp_mean, 4),
            "fn_mean": round(fn_mean, 4),
        })

    global_drivers.sort(key=lambda d: d["univariate_auc"], reverse=True)
    print("\nTop Global Numeric Drivers vs Error-Cohort Z-Shifts:")
    for d in global_drivers[:12]:
        print(
            f"  {d['feature']:28s} | AUC={d['univariate_auc']:.4f} ({d['direction']}) "
            f"| FP_z={d['fp_vs_tn_zshift']:+.2f} | FN_z={d['fn_vs_tp_zshift']:+.2f} | res_r={d['residual_corr']:+.4f}"
        )

    # Diagnostic 1: Tail outliers (>99th percentile on key continuous features)
    tail_cols = [c for c in ["amount_usd", "distance_from_home_km", "velocity_score", "hours_since_last_txn", "merchant_risk_score", "account_balance"] if c in num_cols]
    tail_mask = np.zeros(n_train, dtype=bool)
    tail_stats = {}
    for col in tail_cols:
        vals = train_df[col].to_numpy(dtype=np.float64)
        q99 = float(np.nanquantile(vals, 0.99))
        m = vals >= q99
        tail_mask |= m
        tail_stats[col] = {
            "q99": round(q99, 4),
            "auc_in_tail": round(roc_auc_fast(y[m], anchor_p[m]), 6),
            "fp_share_in_tail": round(float(mask_fp[m].sum() / max(1, mask_fp.sum())), 4),
            "fn_share_in_tail": round(float(mask_fn[m].sum() / max(1, mask_fn.sum())), 4),
        }

    # Diagnostic 2: Rare categorical combinations
    rare_combo_stats = {}
    if len(cat_cols) >= 2:
        combo_cols = cat_cols[:4]
        combo = train_df[combo_cols].astype(str).agg("|".join, axis=1)
        counts = combo.map(combo.value_counts()).to_numpy()
        rare_mask = counts < 100
        common_mask = ~rare_mask
        rare_combo_stats = {
            "combo_cols": combo_cols,
            "rare_rows": int(rare_mask.sum()),
            "rare_auc": round(roc_auc_fast(y[rare_mask], anchor_p[rare_mask]), 6) if rare_mask.sum() > 50 else None,
            "common_auc": round(roc_auc_fast(y[common_mask], anchor_p[common_mask]), 6),
            "fp_share_rare": round(float(mask_fp[rare_mask].sum() / max(1, mask_fp.sum())), 4),
            "fn_share_rare": round(float(mask_fn[rare_mask].sum() / max(1, mask_fn.sum())), 4),
        }

    # Diagnostic 3: Step-function boundary / decimal artifacts & Neural vs GBDT Disagreement
    nn_rank = (rankdata_avg(oof_dict["ext_fam_neural_net"]) - 0.5) / n_train
    glm_rank = (rankdata_avg(oof_dict["ext_fam_glm"]) - 0.5) / n_train
    tabm_rank = (rankdata_avg(oof_dict["ext_tabm_standalone"]) - 0.5) / n_train
    disagree_nn = np.abs(anchor_rank - nn_rank)
    q90_dis = float(np.quantile(disagree_nn, 0.90))
    high_dis = disagree_nn >= q90_dis
    low_dis = ~high_dis

    disagree_stats = {
        "q90_abs_rank_disagreement": round(q90_dis, 5),
        "anchor_auc_high_disagreement": round(roc_auc_fast(y[high_dis], anchor_p[high_dis]), 6),
        "nn_auc_high_disagreement": round(roc_auc_fast(y[high_dis], nn_rank[high_dis]), 6),
        "tabm_auc_high_disagreement": round(roc_auc_fast(y[high_dis], tabm_rank[high_dis]), 6),
        "blend_50_50_auc_high_disagreement": round(roc_auc_fast(y[high_dis], 0.85 * anchor_rank[high_dis] + 0.15 * nn_rank[high_dis]), 6),
        "anchor_auc_low_disagreement": round(roc_auc_fast(y[low_dis], anchor_p[low_dis]), 6),
        "fp_share_high_disagreement": round(float(mask_fp[high_dis].sum() / max(1, mask_fp.sum())), 4),
        "fn_share_high_disagreement": round(float(mask_fn[high_dis].sum() / max(1, mask_fn.sum())), 4),
    }

    # Diagnostic 4: Index / temporal block stability (5 sequential blocks of train.csv)
    block_aucs = []
    block_size = n_train // 5
    for b in range(5):
        s = b * block_size
        e = (b + 1) * block_size if b < 4 else n_train
        block_aucs.append({
            "block": b,
            "fraud_rate": round(float(y[s:e].mean()), 5),
            "anchor_auc": round(roc_auc_fast(y[s:e], anchor_p[s:e]), 6),
            "tabm_auc": round(roc_auc_fast(y[s:e], tabm_rank[s:e]), 6),
        })

    print("\nError Mechanism Diagnostics:")
    print(f"  Tail Outliers (>99th pct across {len(tail_cols)} cols): FP share = {mask_fp[tail_mask].sum()/max(1,mask_fp.sum()):.3f}, FN share = {mask_fn[tail_mask].sum()/max(1,mask_fn.sum()):.3f}")
    if rare_combo_stats:
        print(f"  Rare Categorical Combos (<100 rows): rare AUC = {rare_combo_stats['rare_auc']} vs common AUC = {rare_combo_stats['common_auc']}")
    print(f"  GBDT-vs-Neural High Disagreement (top 10%): Anchor AUC = {disagree_stats['anchor_auc_high_disagreement']} | 85/15 Blend AUC = {disagree_stats['blend_50_50_auc_high_disagreement']} | FN share = {disagree_stats['fn_share_high_disagreement']:.3f}")
    print("  Sequential Block AUCs:", [(b["block"], b["anchor_auc"], b["fraud_rate"]) for b in block_aucs])

    report = {
        "phase1_submission_stats": sub_stats,
        "phase1_spearman_matrix": {r: {c: round(float(rho_df.loc[r, c]), 6) for c in names} for r in names},
        "phase1_redundant_pairs_gt_099": redundant_pairs,
        "phase1_orthogonal_pairs_le_099": sorted(diverse_pairs, key=lambda r: r["spearman_rho"]),
        "phase2_oof_metrics": oof_metrics,
        "phase2_oof_spearman_vs_anchor": {k: round(float(oof_rho_df.loc[anchor_key, k]), 6) for k in oof_names},
        "phase2_global_drivers": global_drivers,
        "phase2_tail_outlier_stats": tail_stats,
        "phase2_rare_categorical_stats": rare_combo_stats,
        "phase2_gbdt_vs_neural_disagreement": disagree_stats,
        "phase2_temporal_block_stability": block_aucs,
    }

    out_path = REPO_ROOT / "reports" / "breakthrough_v48_phase1_phase2_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 1 & Phase 2 audit report to: {out_path}")


if __name__ == "__main__":
    main()
