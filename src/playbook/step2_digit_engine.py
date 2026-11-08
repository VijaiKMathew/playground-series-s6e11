"""Step 2: Continuous Float Digit Representation Engine.

Decomposes continuous numerical floats into discrete precision artifacts:
cents, integer components, decimal cutoffs, length of integer, and most-significant digits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_FLOAT_COLS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]


def extract_digit_representations(
    df: pd.DataFrame,
    float_cols: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Extract sub-penny and structural digit keys from continuous float columns."""
    if float_cols is None:
        float_cols = [c for c in DEFAULT_FLOAT_COLS if c in df.columns]

    keys: dict[str, np.ndarray] = {}
    for c in float_cols:
        x = df[c].values
        # 1. Cents (sub-penny rounding artifact)
        keys[f"cents_{c}"] = (np.round(x * 100) % 100).astype(np.int64)
        # 2. Integer floor component
        int_part = np.floor(x).astype(np.int64)
        keys[f"int_{c}"] = int_part
        # 3. Tens bucket
        keys[f"ten_{c}"] = np.floor(x / 10.0).astype(np.int64)
        # 4. Deciles of tenths
        keys[f"dec_{c}"] = np.floor(x * 10.0 + 1e-6).astype(np.int64)
        # 5. String length + most significant digits
        s_int = pd.Series(int_part).astype(str)
        keys[f"l1_{c}"] = (s_int.str.len() * 10 + s_int.str[0].astype(int)).values
        keys[f"l2_{c}"] = (s_int.str.len() * 100 + s_int.str[:2].astype(int)).values

    return keys
