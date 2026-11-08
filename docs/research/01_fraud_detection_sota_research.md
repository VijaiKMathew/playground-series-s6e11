# Comprehensive Research: Competitive Credit Card Fraud & Tabular SOTA

**Author / Team:** zoro-in-action  
**Domain:** Credit Card Fraud Detection & Tabular Competitive Machine Learning  
**Target Metric:** ROC-AUC  

---

## 1. Landmark Competitions & Winning Architectures

### A. IEEE-CIS Fraud Detection (Kaggle Featured Challenge, \$20,000)
- **1st Place Solution (Chris Deotte & Konstantin Yakovlev — FraudSquad)**:
  - **Conceptual Breakthrough**: Client/Card-centric modeling rather than isolated row classification. Built synthetic `UID` groupings combining card traits, addresses, and device signatures.
  - **Specialization of GBDT Models**:
    - **XGBoost**: Dominated predictions for *known clients* (historical recurring patterns).
    - **LightGBM**: Excelled at *unknown clients* (cold start / new merchants & devices).
    - **CatBoost**: Dominated *unclear / noisy links*.
  - **Stacking Meta-Model**: LightGBM meta-learner trained on OOF predictions of CatBoost and XGBoost.
  - **Post-Processing (Client Smoothing)**: Aggregated predictions across identical client UIDs, smoothing probabilities to the client mean, yielding an immediate `+0.001` jump on private LB.

### B. Playground Series S6E11 (Predicting Credit Card Fraud)
- **Synthetic Data Generation Artifacts**: Tabular datasets synthesized via CTGAN / Tabula / LLM models exhibit unique precision patterns.
- **Floating-point Digit Features**: Exact cents (`cents_col`), integer components (`int_col`), deciles, digit lengths, and most-significant digits (`l1_col`, `l2_col`) capture generation boundaries and artifact boundaries that deep trees miss.
- **GLM Boosting Residuals (megayak & goodpjw2008)**:
  - Using Newton-Cholesky `LogisticRegression` on out-of-fold target-encoded feature logits establishes a robust linear baseline.
  - Shallow GBDT trees (depth 2 to 3, leaves 4) fit solely on the residuals via `init_score` / `base_margin`.
  - Orthogonal Language Model representations (e.g. GPT-2 sequence probability heads) break tree correlation ceilings.

---

## 2. Advanced Feature Engineering Ladder

1. **Velocity & Mobility Kinetics**:
   - `amount_usd / (hours_since_last_txn + 0.1)` (spending intensity).
   - `distance_from_home_km / (hours_since_last_txn + 0.1)` (impossible travel velocity flag).
   - `txn_count_last_24h / (hours_since_last_txn + 0.1)`.
2. **Account Depletion Dynamics**:
   - `amount_to_balance_ratio = amount_usd / (account_balance_usd + 1.0)`.
   - `amount_exceeds_balance = (amount_usd > account_balance_usd).astype(int)`.
3. **High-Order Statistically Filtered Interaction Pairs**:
   - Evaluated via log-likelihood G-tests: `j_category_risk`, `j_foreign_ip`, `j_category_amount`, `j_txn_velocity`, `j_newmerchant_weekday`, `j_scam_velocity`.
4. **Digit-Level Representation**:
   - `cents_amount_usd = round(amount * 100) % 100`.
   - `dec_hours_since_last_txn = floor(hours * 10)`.

---

## 3. Pipeline, Preprocessing & Unbiased Handling

- **Leak-Free Out-Of-Fold Encodings**:
  - Double-nested Stratified K-Fold target encoding (`m0=50`, `m1=2000`, `smooth=20.0`).
  - Strict isolation: training statistics calculated solely within training folds.
- **Handling Class Imbalance**:
  - Tree algorithms tuned with `min_child_samples=100`, `colsample_bytree=0.5..0.8`, `subsample=0.8`.
  - Probability output calibrated on Stratified 5-Fold splits.
- **Handling Data Shift & Transductive Pseudo-Labeling**:
  - Soft out-of-fold pseudo-labeling with transductive GLM smoothing (`alpha=0.1..0.5`) across unlabelled test samples.

---

## 4. Ensembling & Meta-Stacking Paradigms

1. **Rank Transformation Blending**:
   - Converting diverse paradigm outputs to normalized percentile ranks:
     $$R(p) = \frac{\text{rank}(p) - 0.5}{N}$$
   - Eliminates scale distortion and probability miscalibration between neural nets and tree ensembles.
2. **Power Averaging (Generalized p-Norm)**:
   - Amplifies confident fraud indicators:
     $$P_{\text{power}} = \left( \sum_{i=1}^M w_i \cdot p_i^p \right)^{1/p}$$
3. **Multi-Paradigm Stacking Hierarchy**:
   - Level 0: Shallow LightGBM, CatBoost (Bernoulli bootstrap), XGBoost hist, Explainable Boosting Machines (EBM), RealMLPs, and GPT-2 tokenizers.
   - Level 1: Ridge Logistic Regression / Newton-Cholesky meta-classifier on logit-rank representations.
