"""Advanced Feature Engineering ladder:
1. Exact float digit keys (cents, int, dec, len+leading digits)
2. High-signal joint categorical/numerical interactions
3. Additive GLM risk modeling
4. Out-of-fold target encoding
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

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

JOINT_SPECS = [
    ("j_category_risk", ("merchant_category", "merchant_risk_score")),
    ("j_foreign_ip", ("is_foreign_transaction", "ip_country_mismatch")),
    ("j_category_amount", ("merchant_category", "q:amount_usd")),
    ("j_txn_velocity", ("txn_count_last_24h", "q:velocity_score")),
    ("j_category_age", ("merchant_category", "customer_age")),
    ("j_amount_risk", ("q:amount_usd", "q:merchant_risk_score")),
    ("j_hours_velocity", ("q:hours_since_last_txn", "q:velocity_score")),
    ("j_age_risk", ("customer_age", "q:merchant_risk_score")),
    ("j_newmerchant_weekday", ("is_new_merchant", "day_of_week")),
    ("j_scam_velocity", ("is_ai_generated_scam_attempt", "q:velocity_score")),
    ("j_age_cardage", ("customer_age", "card_age_months")),
    ("j_hour_weekday", ("time_of_day_hour", "day_of_week")),
    ("j_txn_age", ("txn_count_last_24h", "customer_age")),
]


def extract_digit_keys(df: pd.DataFrame) -> dict[str, np.ndarray]:
    K = {}
    for c in CATS + FLAGS + NUMS:
        if c in df.columns:
            K[f"v_{c}"] = df[c].astype(str).values if c in CATS else df[c].values

    for c in FLOATS:
        if c in df.columns:
            x = df[c].values
            K[f"cents_{c}"] = (np.round(x * 100) % 100).astype(np.int64)
            K[f"int_{c}"] = np.floor(x).astype(np.int64)
            K[f"ten_{c}"] = np.floor(x / 10).astype(np.int64)
            K[f"dec_{c}"] = np.floor(x * 10 + 1e-6).astype(np.int64)

            i = pd.Series(np.floor(x).astype(np.int64)).astype(str)
            K[f"l1_{c}"] = (i.str.len() * 10 + i.str[0].astype(int)).values
            K[f"l2_{c}"] = (i.str.len() * 100 + i.str[:2].astype(int)).values
    return K


def joint_col(df: pd.DataFrame, c: str) -> pd.Series:
    if c.startswith("q:"):
        return pd.qcut(df[c[2:]], 10, labels=False, duplicates="drop")
    return df[c]


def joint_code(df: pd.DataFrame, cols: tuple[str, ...]) -> np.ndarray:
    k = np.zeros(len(df), np.int64)
    for c in cols:
        u = pd.factorize(joint_col(df, c))[0]
        k = k * (u.max() + 1) + u
    return pd.factorize(k)[0]


def te_rate(k: np.ndarray, t: np.ndarray, ncat: int, prior: float, smooth: float = 20.0) -> np.ndarray:
    s = np.bincount(k, weights=t, minlength=ncat)
    n = np.bincount(k, minlength=ncat)
    return (s + prior * smooth) / (n + smooth)
