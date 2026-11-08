# Pipeline & Modeling Architecture

## 1. End-to-End Pipeline Workflow

The repository implements a structured, reproducible ML engineering pipeline designed for fast iteration, cross-validation discipline, and leak-free feature engineering.

```mermaid
flowchart TD
    A["Raw Kaggle Data<br/>(data/competition/*.csv)"] --> B["Preprocessing & Splitting<br/>(src/make_folds.py)"]
    B --> C["Stratified 5-Fold Parquets<br/>(data/processed/*.parquet)"]
    C --> D["Feature Engineering<br/>(src/features.py)"]
    D --> E["Cross-Validation Training<br/>(src/train_fast_baseline.py)"]
    E --> F["Out-Of-Fold Evaluation<br/>(ROC AUC = 0.94097)"]
    E --> G["Test Ensembling / Averaging"]
    G --> H["Submission Candidate<br/>(submission.csv)"]
    H --> I["Pre-flight Checks<br/>(tools/checks/*.py)"]
    I --> J["Kaggle Submission<br/>(Public LB = 0.94261)"]
```

---

## 2. Preprocessing & Stratified Splitting (`src/make_folds.py`)

Because fraud represents only ~1.67% of the total dataset, random splitting risks fold-to-fold class distribution shifts. We use a **5-Fold Stratified K-Fold** splitting strategy with a fixed seed (`random_state=42`).

### Splitting Protocol:
- **Number of Folds:** 5
- **Stratification Target:** `is_fraud`
- **Output Storage:** `train.parquet` and `test.parquet` in `data/processed/`
- **Compression & I/O:** Parquet format reduces file read latency by over 80% and ensures strict type preservation across runs without repeated CSV parsing overhead.

---

## 3. Feature Engineering (`src/features.py`)

The feature engineering layer calculates non-linear domain features based on financial fraud mechanics:

### 3.1 Composite Risk Indicators
- **`risk_flags_sum`**: Sum of all 6 security boolean flags (`used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_foreign_transaction`, `is_new_merchant`, `is_ai_generated_scam_attempt`). Directly quantifies compound risk anomalies.

### 3.2 Balance & Amount Dynamics
- **`amount_to_balance_ratio`**: $\frac{\text{amount\_usd}}{\text{account\_balance\_usd} + 1.0}$
- **`amount_exceeds_balance`**: Binary indicator whether the transaction amount is strictly greater than the customer's recorded liquid account balance.
- **Log Transforms**: $\log(1 + \text{amount\_usd})$ and $\log(1 + \text{account\_balance\_usd})$ to stabilize high skewness and extreme tail spend values.

### 3.3 Velocity & Rate Ratios
- **`amount_per_hour_since_last`**: $\frac{\text{amount\_usd}}{\text{hours\_since\_last\_txn} + 0.1}$
- **`txns_per_hour_rate`**: $\frac{\text{txn\_count\_last\_24h}}{\text{hours\_since\_last\_txn} + 0.1}$
- **`velocity_times_amount`**: Interaction between composite `velocity_score` and `log_amount`.
- **`velocity_times_risk`**: Interaction between composite `velocity_score` and `merchant_risk_score`.

### 3.4 Spatial & Travel Plausibility
- **`log_distance`**: $\log(1 + \text{distance\_from\_home\_km})$
- **`distance_per_hour`**: $\frac{\text{distance\_from\_home\_km}}{\text{hours\_since\_last\_txn} + 0.1}$ (tests whether physical travel between consecutive transactions exceeds plausible human speeds).

### 3.5 Tenure & Temporal Cyclics
- **`card_tenure_ratio`**: Ratio of card account age relative to customer lifespan: $\frac{\text{card\_age\_months} / 12}{\text{customer\_age} + 1.0}$.
- **Cyclic Hour Encoding**: $\sin\left(\frac{2\pi \cdot \text{hour}}{24}\right)$ and $\cos\left(\frac{2\pi \cdot \text{hour}}{24}\right)$.
- **Cyclic Day of Week**: $\sin\left(\frac{2\pi \cdot \text{dow}}{7}\right)$ and $\cos\left(\frac{2\pi \cdot \text{dow}}{7}\right)$.
- **`is_night`**: Flag indicating high-risk transaction window (between 0:00 and 05:59 local time).

---

## 4. Model Architecture & Hyperparameters (`src/train_fast_baseline.py`)

The baseline model utilizes **LightGBM Classifier** (`LGBMClassifier`) trained independently across the 5 stratified folds.

### Key Hyperparameters:
```python
LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42 + fold,
    n_jobs=-1
)
```

### Categorical Handling:
Categorical features (`merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`) are cast to pandas `category` dtype, allowing LightGBM's native optimal categorical binning (Fisher's exact test split finding) without one-hot expansion.

---

## 5. Validation Results & Correlation

| Metric | Cross-Validation (OOF) | Public Leaderboard | Difference ($\Delta$) |
| :--- | :--- | :--- | :--- |
| **ROC AUC** | **0.94097** | **0.94261** | $+0.00164$ |

The strong alignment between Local CV and Public Leaderboard ($\approx 0.0016$ spread) demonstrates that our local 5-fold Stratified split is representative of the test distribution without sign of data leakage or overfitting.
