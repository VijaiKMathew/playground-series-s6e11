"""Preprocess raw train and test CSVs to Parquet with StratifiedKFold splits."""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from qaggle.repo import (
    train_path,
    test_path,
    train_parquet_path,
    test_parquet_path,
    processed_root,
)


def main() -> None:
    t0 = time.time()
    processed_root().mkdir(parents=True, exist_ok=True)

    print("Loading train.csv...")
    train = pd.read_csv(train_path())
    print("Loading test.csv...")
    test = pd.read_csv(test_path())

    print(f"Train shape: {train.shape}, Test shape: {test.shape}")
    print(f"Target distribution:\n{train['is_fraud'].value_counts(normalize=True)}")

    # Add 5-fold Stratified split
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(train, train["is_fraud"])):
        train.loc[val_idx, "fold"] = fold

    print(f"Saving to {train_parquet_path()} and {test_parquet_path()}...")
    train.to_parquet(train_parquet_path(), index=False)
    test.to_parquet(test_parquet_path(), index=False)
    print(f"Done in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
