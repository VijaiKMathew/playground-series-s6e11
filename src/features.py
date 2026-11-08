"""Feature engineering for Credit Card Fraud Detection (Playground S6E11)."""

from __future__ import annotations

import numpy as np
import pandas as pd


CATEGORICAL_COLS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
]

BOOLEAN_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

NUMERIC_COLS = [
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


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute high-signal interactions, ratios, flags, and aggregations."""
    data = df.copy()

    # Convert booleans to int
    for col in BOOLEAN_COLS:
        if col in data.columns:
            data[col] = data[col].astype(int)

    # 1. Total risk indicator sum
    risk_flags = [c for c in BOOLEAN_COLS if c in data.columns]
    data["risk_flags_sum"] = data[risk_flags].sum(axis=1)

    # 2. Amount and Balance interactions
    # Fraudsters often deplete accounts or transact relative to balance
    data["amount_to_balance_ratio"] = data["amount_usd"] / (data["account_balance_usd"] + 1.0)
    data["amount_exceeds_balance"] = (data["amount_usd"] > data["account_balance_usd"]).astype(int)
    data["log_amount"] = np.log1p(np.maximum(0, data["amount_usd"]))
    data["log_balance"] = np.log1p(np.maximum(0, data["account_balance_usd"]))

    # 3. Transaction velocity & frequency interactions
    # Velocity vs time elapsed
    data["amount_per_hour_since_last"] = data["amount_usd"] / (data["hours_since_last_txn"] + 0.1)
    data["txns_per_hour_rate"] = data["txn_count_last_24h"] / (data["hours_since_last_txn"] + 0.1)
    data["velocity_times_amount"] = data["velocity_score"] * data["log_amount"]
    data["velocity_times_risk"] = data["velocity_score"] * data["merchant_risk_score"]

    # 4. Location and mobility anomalies
    data["log_distance"] = np.log1p(np.maximum(0, data["distance_from_home_km"]))
    data["distance_per_hour"] = data["distance_from_home_km"] / (data["hours_since_last_txn"] + 0.1)

    # 5. Age & Card tenure interactions
    data["card_tenure_ratio"] = (data["card_age_months"] / 12.0) / (data["customer_age"] + 1.0)

    # 6. Time cyclics
    hour_rad = 2 * np.pi * data["time_of_day_hour"] / 24.0
    data["sin_hour"] = np.sin(hour_rad)
    data["cos_hour"] = np.cos(hour_rad)

    dow_rad = 2 * np.pi * data["day_of_week"] / 7.0
    data["sin_dow"] = np.sin(dow_rad)
    data["cos_dow"] = np.cos(dow_rad)

    # Night time flag (0 to 6 AM)
    data["is_night"] = ((data["time_of_day_hour"] >= 0) & (data["time_of_day_hour"] <= 5)).astype(int)

    # Convert categoricals to category dtype for LightGBM/CatBoost
    for col in CATEGORICAL_COLS:
        if col in data.columns:
            data[col] = data[col].astype("category")

    return data
