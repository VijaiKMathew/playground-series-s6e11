"""Loop Engineering v41: Top-5 REA Apex Fusion Engine.

Synthesizes:
1. Frontier Anchor (LB 0.95423, Rank 17): cand5 (ref 0.95417 + 0.18 * delta_neural)
2. REA Generator Fingerprint Signals:
   - Tenths-place decimal quantization features (merchant_risk_score, velocity_score, hours_since_last_txn)
   - Repeated account_balance_usd empirical Bayes target encoding
3. Multi-Paradigm Deep Representation Bank:
   - 10-Fold Bipartite Depth-3 Oblivious Trees (0.951629 AUC)
   - 10-Fold TabNet Sparse Attention GBDT (0.950643 AUC)
   - 5-Fold Swap-Noise DAE Bottleneck (0.950481 AUC)
   - 5-Fold FT-Transformer Residual Network (0.950047 AUC)
   - 10-Fold Contrastive Graph Attention Network GBDT (0.949538 AUC)
4. Evaluates Convex Logit-Rank Combinations targeting Top 5 (>= 0.95449).
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def rank_norm(x: np.ndarray) -> np.ndarray:
    """Transform predictions to uniform rank probabilities [0, 1]."""
    return (rankdata(x) - 0.5) / len(x)


def to_logit(x: np.ndarray) -> np.ndarray:
    """Transform ranked predictions to logit space with extreme probability clipping."""
    u = np.clip(rank_norm(x), 1e-7, 1.0 - 1e-7)
    return logit(u)


def build_generator_fingerprint_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Extract decimal modulo features and empirical Bayes balance priors."""
    print("Extracting REA synthetic generator fingerprint features...")
    y = train_df["is_fraud"].values

    decimal_cols = [
        "merchant_risk_score",
        "velocity_score",
        "hours_since_last_txn",
        "amount_usd",
        "distance_from_home_km",
    ]

    for col in decimal_cols:
        train_df[f"d1_{col}"] = np.floor((np.abs(train_df[col].values) % 1.0) * 10).astype(int)
        test_df[f"d1_{col}"] = np.floor((np.abs(test_df[col].values) % 1.0) * 10).astype(int)

    # 2-way digit interactions
    train_df["d1_mrisk_x_velo"] = train_df["d1_merchant_risk_score"] * 10 + train_df["d1_velocity_score"]
    test_df["d1_mrisk_x_velo"] = test_df["d1_merchant_risk_score"] * 10 + test_df["d1_velocity_score"]

    train_df["d1_hours_x_velo"] = train_df["d1_hours_since_last_txn"] * 10 + train_df["d1_velocity_score"]
    test_df["d1_hours_x_velo"] = test_df["d1_hours_since_last_txn"] * 10 + test_df["d1_velocity_score"]

    # Empirical Bayes target encoding for account_balance_usd
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    bal_oof = np.zeros(len(train_df))
    global_mean = y.mean()
    smoothing = 50.0

    for tr_idx, val_idx in skf.split(train_df, y):
        stats = train_df.iloc[tr_idx].groupby("account_balance_usd")["is_fraud"].agg(["count", "mean"])
        eb = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
        bal_oof[val_idx] = train_df.iloc[val_idx]["account_balance_usd"].map(eb.to_dict()).fillna(global_mean).values

    stats_full = train_df.groupby("account_balance_usd")["is_fraud"].agg(["count", "mean"])
    eb_full = (stats_full["count"] * stats_full["mean"] + smoothing * global_mean) / (stats_full["count"] + smoothing)
    bal_test = test_df["account_balance_usd"].map(eb_full.to_dict()).fillna(global_mean).values

    train_df["bal_eb_te"] = bal_oof
    test_df["bal_eb_te"] = bal_test

    # Digit interaction Bayes target encoding
    d1_oof = np.zeros(len(train_df))
    for tr_idx, val_idx in skf.split(train_df, y):
        stats = train_df.iloc[tr_idx].groupby("d1_mrisk_x_velo")["is_fraud"].agg(["count", "mean"])
        eb = (stats["count"] * stats["mean"] + 30.0 * global_mean) / (stats["count"] + 30.0)
        d1_oof[val_idx] = train_df.iloc[val_idx]["d1_mrisk_x_velo"].map(eb.to_dict()).fillna(global_mean).values

    stats_d1_full = train_df.groupby("d1_mrisk_x_velo")["is_fraud"].agg(["count", "mean"])
    eb_d1_full = (stats_d1_full["count"] * stats_d1_full["mean"] + 30.0 * global_mean) / (stats_d1_full["count"] + 30.0)
    d1_test = test_df["d1_mrisk_x_velo"].map(eb_d1_full.to_dict()).fillna(global_mean).values

    train_df["d1_mrisk_velo_te"] = d1_oof
    test_df["d1_mrisk_velo_te"] = d1_test

    return train_df, test_df


def main():
    root = Path(__file__).resolve().parent.parent
    train_path = root / "data" / "competition" / "train.csv"
    test_path = root / "data" / "competition" / "test.csv"

    print("Loading data...")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    y = train["is_fraud"].values.astype(bool)

    # 1. Build REA generator fingerprint features
    train, test = build_generator_fingerprint_features(train, test)

    # Fast shallow booster on fingerprint features
    print("Fitting generator fingerprint shallow booster...")
    fp_features = [
        "bal_eb_te", "d1_mrisk_velo_te",
        "d1_merchant_risk_score", "d1_velocity_score", "d1_hours_since_last_txn",
        "d1_amount_usd", "d1_distance_from_home_km",
        "d1_mrisk_x_velo", "d1_hours_x_velo"
    ]
    for c in ["d1_mrisk_x_velo", "d1_hours_x_velo"]:
        train[c] = train[c].astype("category")
        test[c] = test[c].astype("category")

    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    oof_fp = np.zeros(len(train))
    test_fp_folds = np.zeros(len(test))

    fp_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 8,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "verbose": -1,
        "n_estimators": 400,
        "random_state": 42
    }

    for _fold, (tr_idx, val_idx) in enumerate(skf.split(train, y)):
        X_tr, y_tr = train[fp_features].iloc[tr_idx], y[tr_idx]
        X_val, y_val = train[fp_features].iloc[val_idx], y[val_idx]
        model = lgb.LGBMClassifier(**fp_params)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(30, verbose=False)])
        oof_fp[val_idx] = model.predict_proba(X_val)[:, 1]
        test_fp_folds += model.predict_proba(test[fp_features])[:, 1] / 5.0

    print(f"Generator Fingerprint Model OOF AUC: {roc_auc_score(y, oof_fp):.6f}")

    # 2. Load the frontier baseline cand5 (LB 0.95423, Rank 17)
    cand5_path = root / "scratch" / "cand5_neural_weight_018.csv"
    cand5 = pd.read_csv(cand5_path)["is_fraud"].values
    z_cand5 = to_logit(cand5)

    # 3. Load deep representations
    test_obliv = np.load(root / "scratch" / "test_bipartite_gb_obliv10.npy")
    test_tabnet = np.load(root / "scratch" / "test_tabnet_sparse_gbdt10.npy")
    test_dae = np.load(root / "scratch" / "test_swap_dae_bottleneck.npy")
    test_ftt = np.load(root / "scratch" / "test_ft_transformer_res.npy")
    test_gat = np.load(root / "scratch" / "test_contrastive_gat_gbdt10.npy")

    z_obliv = to_logit(test_obliv)
    z_tabnet = to_logit(test_tabnet)
    z_dae = to_logit(test_dae)
    z_ftt = to_logit(test_ftt)
    z_gat = to_logit(test_gat)
    z_fp = to_logit(test_fp_folds)

    # Formulate Top-5 Apex Candidate Submissions:
    # Blend A (Conservative Apex: high fidelity to cand5 + orthogonal deep boost + fingerprint)
    z_top5_a = (
        0.88 * z_cand5 +
        0.04 * z_obliv +
        0.03 * z_tabnet +
        0.02 * z_ftt +
        0.015 * z_dae +
        0.015 * z_fp
    )

    # Blend B (Balanced Top-5 Attack: stronger fingerprint + GAT representation)
    z_top5_b = (
        0.82 * z_cand5 +
        0.06 * z_obliv +
        0.04 * z_tabnet +
        0.03 * z_gat +
        0.025 * z_dae +
        0.025 * z_fp
    )

    # Blend C (Frontier Innovation Apex: targeted neural + fingerprint infusion)
    z_top5_c = (
        0.85 * z_cand5 +
        0.05 * z_fp +
        0.04 * z_obliv +
        0.03 * z_tabnet +
        0.03 * z_ftt
    )

    subs = {
        "submission_loop_v41_top5_apex_a.csv": expit(z_top5_a),
        "submission_loop_v41_top5_apex_b.csv": expit(z_top5_b),
        "submission_loop_v41_top5_apex_c.csv": expit(z_top5_c),
    }

    out_dir = root / "submissions"
    out_dir.mkdir(exist_ok=True)

    for filename, preds in subs.items():
        out_sub = pd.DataFrame({"id": test["id"], "is_fraud": preds})
        filepath = out_dir / filename
        out_sub.to_csv(filepath, index=False)
        corr_cand5 = np.corrcoef(preds, cand5)[0, 1]
        print(f"Generated {filename}: {len(out_sub)} rows, corr with cand5={corr_cand5:.6f}")

    # Primary selection promoted to submission.csv and candidate
    best_file = out_dir / "submission_loop_v41_top5_apex_a.csv"
    root_sub = root / "submission.csv"
    import shutil
    shutil.copyfile(best_file, root_sub)
    print(f"\nPromoted {best_file.name} to {root_sub}")


if __name__ == "__main__":
    main()
