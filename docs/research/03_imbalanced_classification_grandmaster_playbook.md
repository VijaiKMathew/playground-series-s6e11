# Grandmaster Playbook: Imbalanced Classification & ROC-AUC Optimization

## 1. Executive Summary & Core Principle

In tabular competitions evaluating **ROC-AUC** (such as IEEE-CIS Fraud, Amex Default, Home Credit, and Playground S6E11), top Grandmasters operate on a fundamental invariant:

$$\text{ROC-AUC is strictly a rank-order metric. It is invariant to any strictly monotonic transformation } g(p):$$

$$\text{AUC}(y, p) \equiv \text{AUC}(y, g(p)) \quad \forall \; g'(p) > 0$$

Because ROC-AUC evaluates the pairwise probability:

$$P(\hat{y}_{\text{pos}} > \hat{y}_{\text{neg}})$$

calibrated probabilities and absolute threshold cutoffs ($0.5$) are irrelevant to the pure evaluation score. Success is driven entirely by **relative separation of ranks**.

---

## 2. Why Grandmasters Reject SMOTE & Resampling for GBDTs

```mermaid
flowchart TD
    A["Raw Imbalanced Tabular Data"] --> B{"Optimization Route"}
    B -->|"Traditional Advice (Textbook)"| C["SMOTE / Synthetic Oversampling"]
    B -->|"Grandmaster Standard"| D["Preserve Natural Base Rate"]
    
    C --> C1["Interpolates across high-dimensional manifolds"]
    C1 --> C2["Introduces boundary noise & unrealistic feature artifacts"]
    C2 --> C3["Distorts calibrated out-of-fold probability ranks"]
    
    D --> D1["Stratified K-Fold Split (Preserves exact prior)"]
    D1 --> D2["LogLoss / Cross-Entropy Gradient Guidance"]
    D2 --> D3["Exact Rank Transformation & Power Averaging"]
    D3 --> D4["SOTA ROC-AUC Generalization"]
```

1. **Information Loss / Artifact Injection**:
   - Random undersampling discards majority samples containing crucial negative patterns.
   - SMOTE creates synthetic points by linear interpolation in feature space. In high-cardinality, non-linear financial data, this places synthetic fraud in impossible regions (e.g. invalid `cvv_retry_count` or synthetic timestamp velocities).
2. **Gradient Split Invariance**:
   - In LightGBM, CatBoost, and XGBoost, split points are found via gradient $g_i$ and hessian $h_i$ histograms. Tuning `scale_pos_weight` shifts the base log-odds but barely modifies optimal tree partition boundaries for sufficiently regularized shallow trees.
3. **The Real Bottleneck**:
   - Severe imbalance is an **information sparsity** problem, not a loss function problem. Grandmasters solve this by engineering dense, high-signal interaction keys, frequency counters, and out-of-fold target encodings.

---

## 3. The 5 Pillars of Winning Imbalanced Fraud Classifiers

| Pillar | Grandmaster Technique | Why It Outperforms |
|---|---|---|
| **1. Validation** | Stratified 5-Fold with fixed random seed | Ensures identical prior across validation and out-of-fold training. |
| **2. Feature Density** | Digit extraction (`cents`, `dec`, integer floors, lengths) | Exposes precision signatures in synthetically generated datasets. |
| **3. Linear Base Modeling** | Additive GLM (`LogisticRegression(solver='newton-cholesky')`) | Stabilizes baseline probabilities and prevents deep trees from memorizing rare negatives. |
| **4. Residual Fitting** | Shallow trees (`depth=2-3`, `num_leaves=4-8`) on `init_score` | GBDTs only learn what the linear model fails to capture, preventing overfitting on rare fraud rows. |
| **5. Meta-Stacking** | Percentile Rank Averaging & Power Averaging | Protects against scale distortion across disparate architectures (GBDT vs. Neural Net vs. LLM). |

---

## 4. Architectural Sequence for Stacking & Rank Blending

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Competitor
    participant FE as Feature & Digit Engine
    participant GLM as Additive GLM (Newton-Cholesky)
    participant GBDT as Residual Trees (Depth 2-3)
    participant LM as LLM / RealMLP Head
    participant Stack as Rank-Transform Meta Stacker
    participant Test as Test Predictions

    Dev->>FE: Raw Financial & Categorical Columns
    FE->>GLM: Out-of-fold Target Encoding Logits
    GLM->>GBDT: Compute Base Margin Logits (za)
    GBDT->>GBDT: Fit Shallow Residual Trees on (y - za)
    FE->>LM: Sequence Tokenization / Deep Features
    GBDT->>Stack: GBDT Out-of-Fold Predictions
    LM->>Stack: Deep Model Predictions
    Stack->>Stack: Transform Columns to Percentile Ranks
    Stack->>Test: Weighted Power Average Blend
```

---

## 5. References & Landmark Solutions

1. **IEEE-CIS Fraud Detection (1st Place)**: Konstantin Yakovlev & Chris Deotte (*FraudSquad*). [Kaggle Discussion](https://www.kaggle.com/c/ieee-cis-fraud-detection/discussion/111284)
2. **American Express - Default Prediction (1st Place)**: Team *lucky shake*. [Kaggle Discussion](https://www.kaggle.com/competitions/amex-default-prediction/discussion/348111)
3. **Home Credit Default Risk (1st & 2nd Place)**: Olivier, Michael Jahrer, and *ikiri_DS*. [Kaggle Discussion](https://www.kaggle.com/c/home-credit-default-risk/discussion/64821)
