"""Fast 5-Fold Stratified LightGBM + HistGradientBoosting Baseline for immediate high-CV submission."""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from qaggle.repo import train_parquet_path, test_parquet_path, repo_root
from features import engineer_features


def main() -> None:
    t0 = time.time()
    print("Loading preprocessed parquet data...")
    train_raw = pd.read_parquet(train_parquet_path())
    test_raw = pd.read_parquet(test_parquet_path())

    print("Engineering features...")
    train = engineer_features(train_raw)
    test = engineer_features(test_raw)

    feature_cols = [c for c in train.columns if c not in ["id", "is_fraud", "fold"]]
    print(f"Features ({len(feature_cols)}): {feature_cols}")

    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))

    n_folds = train["fold"].nunique()
    print(f"\nTraining 5-Fold LightGBM across {len(train):,} samples...")

    for fold in range(n_folds):
        trn_mask = train["fold"] != fold
        val_mask = train["fold"] == fold

        X_tr = train.loc[trn_mask, feature_cols]
        y_tr = train.loc[trn_mask, "is_fraud"]
        X_va = train.loc[val_mask, feature_cols]
        y_val = train.loc[val_mask, "is_fraud"]

        X_te = test[feature_cols]

        model = LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=63,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_tr, y_tr)

        val_pred = model.predict_proba(X_va)[:, 1]
        oof_preds[val_mask] = val_pred
        test_preds += model.predict_proba(X_te)[:, 1] / n_folds

        score = roc_auc_score(y_val, val_pred)
        print(f"Fold {fold} AUC: {score:.5f}")

    total_auc = roc_auc_score(train["is_fraud"], oof_preds)
    print("\n==========================================")
    print(f"Overall 5-Fold OOF ROC-AUC: {total_auc:.5f}")
    print(f"Total time elapsed: {time.time() - t0:.1f}s")
    print("==========================================")

    # Save to submissions
    sub_dir = repo_root() / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)

    sub_file = sub_dir / "submission_baseline_lgbm.csv"
    sub_df = pd.DataFrame({
        "id": test_raw["id"],
        "is_fraud": test_preds,
    })
    sub_df.to_csv(sub_file, index=False)
    print(f"Saved submission to {sub_file}")

    # Copy to root submission.csv
    root_sub = repo_root() / "submission.csv"
    sub_df.to_csv(root_sub, index=False)
    print(f"Saved champion submission to {root_sub}")

    np.save(sub_dir / "oof_baseline_lgbm.npy", oof_preds)


if __name__ == "__main__":
    main()
