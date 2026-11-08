# Data Dictionary & Schema Specification

## 1. Dataset Dimensions & Overview

The dataset represents credit card transactions with customer demographic, spatial, temporal, transactional, and device-level attributes.

| Dataset Split | File Path (Raw) | File Path (Processed) | Row Count | Column Count |
| :--- | :--- | :--- | :--- | :--- |
| **Train** | `data/competition/train.csv` | `data/processed/train.parquet` | **699,960** | 27 (incl. `is_fraud`, `fold`) |
| **Test** | `data/competition/test.csv` | `data/processed/test.parquet` | **299,984** | 25 (incl. `id`) |

### Key Dataset Characteristics:
- **Class Imbalance:**
  - Non-Fraud (`is_fraud = 0`): 688,271 (~98.33%)
  - Fraud (`is_fraud = 1`): 11,689 (~1.67%)
  - Ratio: Approximately **1 fraud event per 59 legitimate transactions**.
- **Data Completeness:** **0 missing values** across both train and test partitions.
- **Data Distribution:** Synthetic data mimicking realistic consumer banking behavior with strong non-linear signal in risk flags and velocity interactions.

---

## 2. Feature Schema & Column Definitions

### 2.1 Identifiers & Target

| Column | Raw Type | Processed Type | Description |
| :--- | :--- | :--- | :--- |
| `id` | `int64` | `int64` | Unique transaction identifier. |
| `is_fraud` | `float64` / `int64` | `float64` | **Target label**: `1.0` if fraudulent transaction, `0.0` if genuine. *(Present only in train)*. |
| `fold` | *N/A* | `int64` | Cross-validation fold identifier ($0$ to $4$) generated via Stratified K-Fold. *(Present only in processed train)*. |

---

### 2.2 Numeric Features (13 Features)

| Column | Type | Range / Example | Description | Fraud Relevance |
| :--- | :--- | :--- | :--- | :--- |
| `amount_usd` | `float64` | $\ge 0.0$ | Transaction amount in USD. | Fraudulent transactions frequently skew towards high-value purchases or small probe amounts. |
| `hours_since_last_txn` | `float64` | $\ge 0.0$ | Elapsed time in hours since the card's previous transaction. | Rapid succession (bursts) indicates account takeover or automated bots. |
| `txn_count_last_24h` | `int64` | $\ge 0$ | Cumulative transaction count on the card in the trailing 24 hours. | High frequency within a short window is a classic velocity indicator. |
| `distance_from_home_km` | `float64` | $\ge 0.0$ | Geometric distance between the customer's registered address and terminal. | Abnormal physical distances or impossible travel velocities indicate card cloning or compromise. |
| `card_age_months` | `int64` | $\ge 0$ | Age of the card account in months. | New cards have different risk profiles compared to established accounts. |
| `customer_age` | `int64` | Years (e.g. 18–90) | Age of the primary account holder. | Demographic segmentation and tenure baselining. |
| `account_balance_usd` | `float64` | $\ge 0.0$ | Current available balance in USD. | Ratio of amount to balance indicates potential account draining. |
| `cvv_retry_count` | `int64` | $0, 1, 2, \dots$ | Number of failed CVV attempts during transaction authorization. | Direct indicator of brute-force guessing or card-not-present fraud. |
| `velocity_score` | `float64` | Continuous | Proprietary composite score measuring frequency and anomaly velocity. | High velocity score strongly correlates with coordinated attack patterns. |
| `time_of_day_hour` | `int64` | $0 - 23$ | Hour of transaction in local time (24-hour format). | Night-time activity (0:00 - 5:00) exhibits elevated fraud baseline probability. |
| `day_of_week` | `int64` | $0 - 6$ | Day of the week (0 = Monday, ..., 6 = Sunday). | Captures weekend vs. weekday spending behavioral shifts. |
| `merchant_risk_score` | `float64` | Continuous $[0, 1]$ | Risk score assigned to the merchant based on historical dispute rates. | Transactions at high-risk merchants require stricter scrutiny. |
| `prior_disputes` | `int64` | $\ge 0$ | Number of historical chargebacks or dispute claims filed by customer. | Historical chargeback propensity. |

---

### 2.3 Categorical Features (5 Features)

| Column | Distinct Values | Categories |
| :--- | :--- | :--- |
| `merchant_category` | 12 | `Crypto Exchange`, `Gift Cards`, `Electronics`, `Online Retail`, `Travel`, `Gaming`, `Groceries`, `Healthcare`, `Restaurants`, `Fuel`, `Streaming`, `Utilities` |
| `card_type` | 5 | `Mastercard`, `Visa`, `Amex`, `RuPay`, `Discover` |
| `auth_method` | 5 | `OTP`, `PIN`, `3D Secure`, `Biometric`, `No Authentication` |
| `channel` | 5 | `Online`, `POS`, `In-App`, `ATM`, `Contactless` |
| `device_type` | 8 | `iPhone`, `Android Phone`, `Windows PC`, `Mac`, `POS Terminal`, `ATM Machine`, `Tablet`, `Smart Watch` |

> **High-Risk Categories:** Categories like `Crypto Exchange`, `Gift Cards`, and transactions using `No Authentication` carry significantly higher fraud likelihoods.

---

### 2.4 Boolean Security & Risk Flags (6 Features)

All boolean columns are binary flags (`True`/`False`), converted to `1`/`0` during preprocessing:

| Column | Description | Anomaly Significance |
| :--- | :--- | :--- |
| `is_foreign_transaction` | Transaction executed outside the card's issuing jurisdiction. | Elevated cross-border fraud risk. |
| `is_new_merchant` | Customer has never previously transacted at this specific merchant. | First-time merchant interaction pattern. |
| `used_vpn` | Connection originated from a known VPN or proxy egress IP. | Anonymization tool commonly used by malicious actors. |
| `ip_country_mismatch` | IP geolocation does not match customer's billing country. | Network vs billing discrepancy. |
| `billing_shipping_mismatch` | Billing address differs from destination delivery address. | Typical of card-not-present package redirection fraud. |
| `is_ai_generated_scam_attempt` | Flag indicating synthetic/AI pattern detection at checkout. | Emerging automated fraud indicator. |
