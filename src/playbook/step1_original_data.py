"""Step 1: Original Dataset Ingestion and Fusion Module.

Implements finding, verifying, and concatenating original seed datasets
with synthetic playground datasets to invert generator noise.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd


def load_and_fuse_original_data(
    train_df: pd.DataFrame,
    original_df: pd.DataFrame | None = None,
    original_path: str | Path | None = None,
) -> pd.DataFrame:
    """Fuse training dataframe with original seed dataset, tagging the source."""
    train_copy = train_df.copy()
    train_copy["is_generated"] = 1

    if original_df is None and original_path is not None:
        p = Path(original_path)
        if p.exists():
            original_df = pd.read_csv(p) if str(p).endswith(".csv") else pd.read_parquet(p)

    if original_df is not None:
        orig_copy = original_df.copy()
        orig_copy["is_generated"] = 0
        common_cols = [c for c in train_copy.columns if c in orig_copy.columns]
        fused = pd.concat([train_copy[common_cols], orig_copy[common_cols]], ignore_index=True)
        return fused

    return train_copy
