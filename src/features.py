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

    # 7. Weighted risk sum and flag bitmask
    data["weighted_risk_sum"] = (
        data.get("ip_country_mismatch", 0) * 3.0
        + data.get("is_foreign_transaction", 0) * 2.5
        + data.get("used_vpn", 0) * 2.0
        + data.get("is_ai_generated_scam_attempt", 0) * 2.5
        + data.get("is_new_merchant", 0) * 1.5
        + data.get("billing_shipping_mismatch", 0) * 1.5
    )

    flag_int = np.zeros(len(data), dtype=int)
    for idx, col in enumerate(BOOLEAN_COLS):
        if col in data.columns:
            flag_int += data[col].astype(int).values << idx
    data["flag_state"] = flag_int

    # 8. Non-linear CVV, Auth and Merchant interactions
    if "cvv_retry_count" in data.columns:
        data["cvv_gt_0"] = (data["cvv_retry_count"] > 0).astype(int)
        data["cvv_is_2_or_more"] = (data["cvv_retry_count"] >= 2).astype(int)
    if "auth_method" in data.columns:
        data["no_auth"] = (data["auth_method"] == "No Authentication").astype(int)
        if "cvv_retry_count" in data.columns:
            data["no_auth_cvv"] = data["no_auth"] * data["cvv_retry_count"]
        if "is_foreign_transaction" in data.columns:
            data["no_auth_foreign"] = data["no_auth"] * data["is_foreign_transaction"].astype(int)
        if "ip_country_mismatch" in data.columns:
            data["no_auth_ip_mismatch"] = data["no_auth"] * data["ip_country_mismatch"].astype(int)

    # 9. Float cents representations
    for c in ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]:
        if c in data.columns:
            data[f"cents_{c}"] = (np.round(data[c] * 100) % 100).astype(int)

    # 10. Grandmaster IEEE-CIS Frequency & Multi-Way Interaction Keys
    if "merchant_category" in data.columns and "card_type" in data.columns:
        data["cat_card"] = data["merchant_category"].astype(str) + "_" + data["card_type"].astype(str)
        data["cat_card"] = data["cat_card"].astype("category")

    if "auth_method" in data.columns and "channel" in data.columns:
        data["auth_channel"] = data["auth_method"].astype(str) + "_" + data["channel"].astype(str)
        data["auth_channel"] = data["auth_channel"].astype("category")

    if "merchant_category" in data.columns and "time_of_day_hour" in data.columns:
        data["cat_tod"] = data["merchant_category"].astype(str) + "_" + (data["time_of_day_hour"] // 4).astype(str)
        data["cat_tod"] = data["cat_tod"].astype("category")

    # 11. Curated Forensics Features (+0.83 bps 5-fold mean AUC in forensics ablation)
    if "velocity_score" in data.columns and "hours_since_last_txn" in data.columns:
        data["ratio_vel_to_hrs"] = data["velocity_score"] / (data["hours_since_last_txn"] + 0.1)
    if (
        "merchant_risk_score" in data.columns
        and "velocity_score" in data.columns
        and "hours_since_last_txn" in data.columns
    ):
        data["poly_cubic_mrk_vel_hrs"] = (
            data["merchant_risk_score"] * data["velocity_score"]
        ) / (data["hours_since_last_txn"] + 1.0)
    if "merchant_category" in data.columns:
        high_risk_cats = {"Crypto Exchange", "Gift Cards", "Gaming", "Electronics"}
        data["is_high_risk_cat"] = data["merchant_category"].astype(str).isin(high_risk_cats).astype(int)
    if "is_foreign_transaction" in data.columns:
        data["domestic_stealth_fraud_index"] = (1 - data["is_foreign_transaction"].astype(int)) * (
            4 * data.get("billing_shipping_mismatch", 0)
            + 4 * data.get("ip_country_mismatch", 0)
            + 5 * data.get("is_ai_generated_scam_attempt", 0)
            + 3 * data.get("used_vpn", 0)
            + 2 * data.get("is_new_merchant", 0)
            + 2 * data.get("is_high_risk_cat", 0)
        )
    if "amount_usd" in data.columns and "customer_age" in data.columns:
        data["amount_to_age_ratio"] = data["amount_usd"] / (data["customer_age"] + 1.0)
    if "velocity_score" in data.columns:
        data["d1_velocity"] = (np.floor(np.abs(data["velocity_score"]) * 10.0 + 1e-6) % 10).astype(int)
    if "merchant_risk_score" in data.columns:
        data["d1_merchant_risk"] = (np.floor(np.abs(data["merchant_risk_score"]) * 10.0 + 1e-6) % 10).astype(int)

    # Convert categoricals to category dtype for LightGBM/CatBoost
    for col in CATEGORICAL_COLS:
        if col in data.columns:
            data[col] = data[col].astype("category")

    return data
