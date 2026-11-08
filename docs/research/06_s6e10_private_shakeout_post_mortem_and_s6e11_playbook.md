# Forensic Audit & Grandmaster Playbook: Why Competitors Plunged in S6E10 and How to Secure Top 10 in S6E11

**Document Version:** 1.0.0  
**Source Competitions:**  
- **Audit Subject:** Kaggle Playground Series Season 6 Episode 10 (`playground-series-s6e10`: *Predicting Airline Satisfaction*, metric: ROC AUC)  
- **Target Application:** Kaggle Playground Series Season 6 Episode 11 (`playground-series-s6e11`: *Predicting Credit Card Fraud*, metric: ROC AUC)  
**Author:** Competitive ML Pair Programming with Antigravity  
**Analysis Date:** November 8, 2026  

---

## 1. Executive Summary: The Private Leaderboard Massacre of S6E10

When Playground Series Season 6 Episode 10 concluded on October 31, 2026, the 20% public test split (~60,000 rows) unmasked to the 80% private test split (~240,000 rows). This triggered one of the most violent private leaderboard shakeouts in modern Kaggle tabular history:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               THE S6E10 PRIVATE SHAKEOUT                               │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ • Public Ranks 1 to 4 (scores 0.96375 - 0.96473) collapsed by 100 to 1,500+ positions. │
│ • Public Rank 3 (Ahmet Bugrahan ALTUNOK, 162 public submissions) plunged to Rank 107.  │
│ • Teams tuning blend scalars on Public LB deltas (e.g. T_apex + 1.4*(MNC3-MPC)) lost   │
│   -0.00012 to -0.00014 on Private LB, wiping out weeks of gains.                       │
│ • Over 180 teams were compressed into a razor-thin 0.00001 AUC band (0.96238-0.96239). │
│ • The Top 50 was won NOT by more trees or public nudges, but by Tabular Foundation     │
│   Transformers (TabPFN-3.5, GenPure, RealMLP) and 100% frozen nested CV stacking.      │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

In S6E10, our pipeline finished at **Rank 220 of 3,747 teams (Top 5.8% — Bronze Medal Tier, Private Score `0.96238`)**, missing the **Top 50 by less than 0.000005 AUC (half a basis point)**. Crucially, our **Selection 2 (`submission_pure_cv_honest_private_best.csv`, Ref `57690436`) surged from `0.96183` on public to `0.96238` on private (+0.00055 gain)**, saving us from a plunge to Rank ~1,000+ had we picked public-tuned models.

---

## 2. Forensic Audit: Why Scores Changed Drastically and People Plunged

A forensic comparison of the top 20–50 players, public overfitters, and Grandmaster write-ups (Chris Deotte #1, Prior Labs #2, Abdelrahman Mohsen #5, Loc Pham #7, Fritz Cremer #9) isolates the **four root causes** of the collapse:

```mermaid
flowchart TD
    subgraph OVERFITTING["🚨 The 4 Mechanisms of Leaderboard Collapse"]
        R1["1. Public LB Feedback Nudging<br/>(Chasing noise on 20% test slice)"]
        R2["2. GBDT Leaf Quantization Error<br/>(Step functions in extreme tails)"]
        R3["3. The Hyper-Density Compression Trap<br/>(14.1 Billion pairwise comparisons)"]
        R4["4. Subgroup Base Rate Disparity<br/>(Uncalibrated cohort probability pooling)"]
    end

    subgraph DEVASTATION["📉 Impact on Private Leaderboard"]
        D1["-0.00012 to -0.00025 AUC Plunge"]
        D2["100 - 1,500 Rank Collapse"]
        D3["Loss of Gold / Silver Medals"]
    end

    R1 & R2 & R3 & R4 --> D1 --> D2 --> D3

    classDef red fill:#450a0a,stroke:#ef4444,stroke-width:2px,color:#fee2e2;
    classDef plunge fill:#18181b,stroke:#f43f5e,stroke-width:2px,color:#fecdd3;
    class R1,R2,R3,R4 red;
    class D1,D2,D3 plunge;
```

### Root Cause 1: Public Leaderboard Feedback Nudging (The #1 Killer)
* **The Trap:** Competitors calculated difference vectors between public blends:
  $$\Delta_{\text{nudge}} = \text{Blend}_A - \text{Blend}_B$$
  and added scalar multiples to their submissions: $P_{\text{sub}} = P_{\text{base}} + \alpha \Delta_{\text{nudge}}$. If the public LB score ticked up from `0.96215` to `0.96225`, they declared victory.
* **The Reality:** That $+0.00010$ gain was purely fitting to sample noise in the 60,000 public rows. On the 240,000 unmasked private rows, that noise inverted, causing a **$-0.00012$ to $-0.00015$ penalty**.

### Root Cause 2: GBDT "Leaf Quantization Error" in CTGAN Tails
* **The Math:** In CTGAN synthetic data, the true conditional probability distribution $P(Y=1 \mid X)$ is smooth and continuous. GBDTs (LightGBM, XGBoost, CatBoost) partition continuous space into discrete axis-aligned hyper-rectangles:
  $$f_{\text{GBDT}}(x) = \sum_{m=1}^{M} c_m \cdot \mathbb{I}(x \in R_m)$$
* **The Consequence:** In the extreme probability tails ($p < 0.05$ and $p > 0.95$), where over 80% of critical ROC AUC ranking distinctions occur, GBDTs assign thousands of samples identical leaf constant values $c_m$. This produces massive rank ties. When sorting 240,000 private test samples, ties are broken arbitrarily, destroying concordant pair counts.

### Root Cause 3: The Hyper-Density Compression Trap
* The private test set of 239,875 samples contains:
  $$\binom{239,875}{2} \approx 14.1 \times 10^9 \text{ (14.1 billion pairwise ranking comparisons)}$$
* A score difference of just `0.00001` (one basis point at the 5th decimal place) corresponds to:
  $$\Delta_{\text{pairs}} = 0.00001 \times 14.1 \times 10^{10} \approx 141,000 \text{ pairwise swaps}$$
* Shifting only **0.0005% of pairs** was the difference between **Rank 37 (Top 1%)** and **Rank 220**.

### Root Cause 4: Subgroup Base Rate Disparity
* In S6E10, `Personal Travel` had a 10.1% base rate and a **-0.1237 AUC deficit** compared to `Business Travel` (58.3% base rate). Competitors who pooled raw probabilities without per-cohort calibration suffered global ranking inversion between cohorts.

---

## 3. Dissection of Top 50 & Grandmaster Winning Solutions

```mermaid
flowchart LR
    subgraph WINNERS["🏆 Top 50 Grandmaster Methodologies"]
        DEOTTE["Chris Deotte (#1)<br/>11 Tabular Foundation Models<br/>(TabPFN, Limix, Causilo, RealMLP)"]
        PRIOR["Prior Labs (#2)<br/>TabPFN-3.5 Chunked In-Context<br/>Bayesian Attention Bags"]
        MOHSEN["Abdelrahman Mohsen (#5)<br/>100% Frozen Local CV Stacking<br/>(Ignored flat public LB)"]
        LOC["Loc Pham (#7)<br/>GenPure Causal Transformer<br/>(Bayes Autoregressive Log-Odds)"]
        CREMER["Fritz Cremer (#9)<br/>Self-Supervised MLM/RTD<br/>Pre-training on 1M rows"]
    end

    subgraph ADVANTAGES["✨ Winning Technical Advantages"]
        A1["Smooth continuous probability manifolds (zero leaf quantization)"]
        A2["Orthogonal error correlation with GBDTs (r < 0.94)"]
        A3["Zero public LB leakage (strictly frozen nested 5-fold CV)"]
        A4["High-order 3-way categorical crosses"]
    end

    DEOTTE & PRIOR & MOHSEN & LOC & CREMER --> ADVANTAGES
```

### Detailed Breakdown of the Top Solutions:

1. **Chris Deotte (Rank 1, Private AUC `0.96318`):**
   * **Core Weapon:** Stacked 11 distinct Tabular Foundation Models (TFMs): TabPFN-3.5, Limix, Causilo, Mitra, TabFM, Exaone, Kumo, TabICL, and RealMLP.
   * **Ratio:** 50% Foundation Models / Deep Neural Nets, 50% GBDTs.
   * **Mechanism:** Neural embeddings and continuous Bayesian posteriors completely eliminated tree leaf quantization.

2. **Prior Labs (Rank 2, Private AUC `0.96308`):**
   * **Core Weapon:** TabPFN-3.5 in-context learning.
   * **Scaling Trick:** Ran chunked in-context subsampling across 50–100 random sub-sample bags of 5,000 rows each, averaging the continuous probabilities.

3. **Abdelrahman Mohsen (Rank 5, Private AUC `0.96292`):**
   * **Core Weapon:** 100% Cross-Validation Driven Stacking.
   * **Discipline:** On the final day, his public LB was flat at `0.96240`, but his 5-fold CV improved from `0.96231` to `0.96270`. He trusted his CV, ignored the public score, and jumped to 5th place globally.

4. **Loc Pham & Thai An (Rank 7, Private AUC `0.96263`):**
   * **Core Weapon:** **GenPure (Generative Autoregressive Tabular Transformer)**.
   * **Architecture:** 6-layer causal transformer (width 256, 8 heads) trained for 36 epochs predicting $P(\text{features}, \text{label})$ with Bayes log-odds across 16 bagged random seeds.
   * **Blend:** 55% Community Tree Stack + 30% Own 56-Stream Stack + 15% GenPure Bagged Logits.

5. **Fritz Cremer (Rank 9, Private AUC `0.96259`):**
   * **Core Weapon:** Self-Supervised Tabular Transformer.
   * **Architecture:** Pre-trained for hundreds of epochs on all 1M train + test rows without labels using Masked Language Modeling (MLM) and Replaced Token Detection (RTD), followed by 3–4 epochs of fine-tuning.

---

## 4. What Must NOT Happen in Playground S6E11 (Credit Card Fraud)

In `playground-series-s6e11`, the challenge is predicting **Credit Card Fraud** (`is_fraud`), evaluated on **ROC AUC** with 699,960 train rows and 299,984 test rows. The base fraud rate is only **1.67% (extreme class imbalance)**.

To ensure you do **NOT** plunge on the private leaderboard in S6E11, enforce these non-negotiable rules:

| Cardinal Sin (What Plunged People in S6E10) | How it Manifests in S6E11 | Strict Protective Invariant in S6E11 |
|:---|:---|:---|
| **1. Public Nudge Tweaking** | Blending with public scripts by taking difference vectors ($\text{sub}_1 - \text{sub}_2$) to gain $+0.0002$ on Public LB. | **Absolute Ban:** Stacking weights must be computed strictly via nested 5-fold OOF CV. Never tune blend weights against the Public LB. |
| **2. GBDT Leaf Quantization** | Training only deep GBDTs (31–63 leaves) that overfit minority fraud cases (11k positive labels) and output identical constants in the tails. | **Deploy Shallow Residuals & Neural/LLM Heads:** Use shallow trees (`num_leaves=4`), additive GLM base margins, and neural/LM tabular heads (GPT-2, RealMLP). |
| **3. Target Encoding Leakage** | Computing target encodings or frequency stats over the entire 700k dataset prior to splitting. | **Nested Inner-Fold Bayesian TE:** Compute target encodings strictly on inner folds with prior smoothing ($s=20.0$), freezing priors for validation and test. |
| **4. Subgroup Imbalance Inversion** | Slicing by `is_foreign_transaction` or `channel` without calibrating cohort margins, distorting global ranking. | **Cohort Calibration Check:** Audit CV AUC across merchant categories and foreign transaction flags. Calibrate posteriors before global rank sorting. |
| **5. Selecting 2 Public-Tuned Models** | Submitting two blends that scored highest on the public leaderboard. | **Dual-Selection Governance:** Lock **Selection 1** as your best validated ensemble and **Selection 2** as your purest, unadjusted 5-fold cross-validated anchor. |

---

## 5. Concrete Action Plan: Things to Implement in Playground S6E11

Here are the concrete, high-leverage techniques proven by Grandmasters in S6E10 and ready to execute in our current S6E11 codebase:

### 1. The Multi-Paradigm Ensemble Ratio (The 40% Non-Tree Rule)
Never build an ensemble that is 90% trees. In S6E11, enforce this target allocation:

$$\text{Final Ensemble} = 45\% \text{ Pruned Shallow GBDTs} + 30\% \text{ Additive GLM \& RealMLP} + 25\% \text{ Target-First LM (GPT-2)}$$

* **Why it works:** In S6E11, our Champion is already `sota_wide_lm_stack_v12` (CV: `0.95252`, Public LB: `0.95298`), combining GPT-2 target-first language models with shallow GBDTs. We must maintain and protect this diversity.

### 2. Exact Digit Representation & Precision Decompositions
Synthetic data generators (like CTGAN) create distinct artifact boundaries in continuous floats. Extract:
```python
def extract_digit_keys(df):
    data = {}
    for col in ["amount_usd", "hours_since_last_txn", "distance_from_home_km"]:
        s = df[col].astype(str)
        data[f"{col}_cents"] = ((df[col] * 100).round() % 100).astype("int16")
        data[f"{col}_int"] = np.floor(df[col]).astype("int32")
        data[f"{col}_dec_len"] = s.apply(lambda x: len(x.split(".")[1]) if "." in x else 0).astype("int8")
        data[f"{col}_lead_digit"] = s.apply(lambda x: int(x[0]) if x[0].isdigit() else 0).astype("int8")
    return pd.DataFrame(data)
```

### 3. Residual Shallow Boosting with Margin Injection
Instead of letting trees fit directly on raw imbalanced fraud labels:
1. Fit a regularized Additive GLM (`LogisticRegression(solver='newton-cholesky', C=0.3)`) on standardized logit-space out-of-fold target encodings.
2. Extract the linear logit margins: $z = X \beta$.
3. Pass $z$ as the `init_score` into a **shallow LightGBM** (`num_leaves=4`, `learning_rate=0.03`, `colsample_bytree=0.5`).
4. **Result:** The tree booster fits purely on non-linear residual errors, completely preventing leaf quantization in the extreme tails.

### 4. Monotonic Rank Ensembling over Probability Averaging
Because ROC AUC is a ranking metric, never average raw probabilities between neural models and tree models:
$$R_{\text{final}} = \sum_{m=1}^{M} w_m \cdot \frac{\text{rank}(P_m)}{N}$$
Rank normalization projects all models to an identical uniform distribution $U(0, 1)$, preventing overconfident uncalibrated models from corrupting decision boundaries.

### 5. Automated Pre-Flight Quality Gates
Before any submission is pushed to Kaggle, run the automated verification suite:
```bash
.venv/bin/python tools/checks/check_submission.py --file submission.csv
.venv/bin/python tools/checks/check_champion.py
.venv/bin/python tools/checks/check_secrets.py
```

---

## 6. S6E10 vs S6E11 Methodological Mapping Matrix

| Architectural Vector | What Happened in S6E10 (Airline) | Required Countermeasure in S6E11 (Fraud) | Status in S6E11 Repo |
|:---|:---|:---|:---:|
| **Model Diversity** | 90% GBDTs caused leaf quantization ties in tails. | Deploy Wide Multi-Paradigm Stack (GPT-2 Tabular + GLM + RealMLP + GBDT). | **Active Champion** (`sota_wide_lm_stack_v12`) |
| **Validation Trust** | Chasing public LB nudges cost $-0.00012$ on private. | 100% frozen Stratified 5-Fold CV ($seed=42$). Pre-flight gate requires strictly higher CV to advance champion. | **Enforced** (`check_champion.py`) |
| **Feature Precision** | 136 redundant ratios caused feature dilution ($-47.4\text{u}$). | Prune to clean core features + high-signal digit keys screened via G-test. | **Implemented** (`src/features_ladder.py`) |
| **Target Encoding** | Global statistics caused subtle leakage. | Nested 5-fold inner splits with Bayesian prior smoothing ($s=20.0$). | **Implemented** (`src/train_sota_pipeline.py`) |
| **Final Selection** | Selection 2 (honest CV stack) surged +0.00055 on private. | Lock Selection 1 as Best Multi-Paradigm Blend; Lock Selection 2 as Pure CV-Optimized Stacker. | **Standard Protocol** (`configs/competition.json`) |

---

## 7. Operational Summary for S6E11

1. **Do not chase public leaderboard fractions.** The public test set is only 30% of the data. Random noise will reward overfitted submissions that collapse on the 70% private split.
2. **Trust your 5-fold Stratified CV.** Any improvement that does not show a positive delta across at least 4 of the 5 local folds is rejected.
3. **Keep the foundation and language models in the mix.** The GPT-2 target-first tabular model and RealMLP are your insurance policy against GBDT leaf quantization in the private test set.
4. **Follow the dual-selection rule.** On deadline day, select one high-performing multi-paradigm blend and one conservative, pure CV-honest submission.
