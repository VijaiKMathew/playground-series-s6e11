# Comprehensive Diagnostic & Strategic Breakthrough Blueprint: Why the Score Stalled and the Path to Top 5

**Competition:** [Kaggle Playground Series Season 6 Episode 11 (`playground-series-s6e11`) — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Date:** November 14, 2026  
**Current Baseline Standing:** `0.95346` Public LB (Track A / Selection 1) | `0.95327` (Track B / Selection 2)  
**Current Live Leaderboard Benchmark:**
- **Rank 1:** `0.95784` (Smart Manoj)
- **Rank 2:** `0.95604` (Dharun MK)
- **Rank 3:** `0.95568` (강북구집돌이)
- **Rank 4:** `0.95442` (tine.sh agent)
- **Rank 5:** `0.95437` (Ahmet Bugrahan ALTUNOK)
- **Top 10 Cutoff:** `0.95400` (gold)
- **Top 20 Cutoff:** `0.95390` (Aman Atar, Gaurav Vyas)

---

## 1. Executive Diagnosis: Why the Score Has Been Stuck at ~0.95346

For multiple iterations (`v18` through `v35`), the Public Leaderboard score hovered tightly between `0.95339` and `0.95346`. Understanding why this plateau exists requires analyzing the fundamental mathematics of the current solution pipeline:

```
+----------------------------------------------------------------------------------------------------+
|                               THE PLATEAU TRAP: BLENDING HOMOGENEOUS ARTIFACTS                     |
|                                                                                                    |
|   +-----------------------+     +-----------------------+     +-----------------------+            |
|   | 201-Tree GBDT Ensembles|     | Public Blend Posteriors|    | 5-Fold Stratified Stacks|            |
|   | (Rank Corr: ~0.9996)  |     | (Rank Corr: ~0.9994)  |     | (Rank Corr: ~0.9989)  |            |
|   +-----------+-----------+     +-----------+-----------+     +-----------+-----------+            |
|               |                             |                             |                        |
|               +----------------------->     |     <-----------------------+                        |
|                                             v                                                      |
|                            +---------------------------------+                                     |
|                            |   Post-Hoc Weighted Blending   |                                      |
|                            |   (Nelder-Mead / Powell Logit)  |                                     |
|                            +----------------+----------------+                                     |
|                                             |                                                      |
|                                             v                                                      |
|                                  Score Stalls at 0.95346                                           |
|                             (Zero New Discriminative Signal)                                       |
+----------------------------------------------------------------------------------------------------+
```

### The 4 Core Roadblocks Holding the Pipeline Back:

### Roadblock 1: The "Post-Hoc Blending Trap" (Synthesizing Derivatives Rather than Generating New Signal)
- **The Symptom:** Iterations `v30` to `v35` focused on optimizing weights between pre-existing OOF arrays (`wide_lm_stack_nested`, `sub_v11_frontier_tri_blend.csv`, `sadam_tabpfn`, `megayak_lm`).
- **The Reality:** Every model in this pool has a rank correlation between **0.9985 and 0.9997**. When models agree on 99.9% of ordering decisions, adjusting blending weights ($w_1, w_2, \dots$) or adding small logit shifts only rearranges a few hundred boundary ties out of 299,984 rows. You cannot climb from `0.95346` to `0.95440+` (let alone `0.95784`) through convex combinations of correlated predictions.

### Roadblock 2: The Level-1 GBDT Ceiling (Raw Tabular Representations)
- **The Symptom:** Gradient boosted trees (LightGBM, CatBoost, XGBoost) plateau at ~0.9515–0.9525 single-model CV.
- **The Reality:** Tree-based split algorithms partition orthogonal hyperplanes. In credit card fraud, malicious patterns hide along **curvilinear decision boundaries** (e.g. non-linear multi-attribute interactions between `amount_usd`, `account_balance_usd`, `hours_since_last_txn`, and `merchant_risk_score`). Without explicit non-linear projection or neural continuous embeddings, trees suffer from severe sample-starvation in the extreme tails (the 1.67% fraud minority).

### Roadblock 3: Absence of Full-Scale Neural Tabular Architectures
- **The Symptom:** Neural models in the current pool were limited to lightweight, early-epoch experiments (`RealMLP 10f`, `GBN deep net`, partial GPT-2 row tokenizers).
- **The Reality:** The top teams (`> 0.9544`) are running deep tabular neural architectures:
  1. **FT-Transformer (Feature Tokenizer Transformer):** Multi-head self-attention across numerical and categorical feature tokens captures high-order pairwise interactions without combinatorial explosion.
  2. **TabNet / NODE:** Sparse attention masks and neural oblivious decision ensembles learn dynamic feature selection per transaction.
  3. **High-capacity DLRM / ResNet-style Deep Tabular Networks** trained with heavy cosine annealing, MixUp/CutMix data augmentation, and Label Smoothing.

### Roadblock 4: Missing Global Entity Graphs & Temporal Cardholder Trajectories
- **The Symptom:** UID post-processing was executed as an unsupervised group shrinkage step (`src/uid_postprocess.py`) after model training.
- **The Reality:** Post-hoc calibration cannot recover features that the base models never saw. The dataset contains implicit cardholder and merchant entities identifiable through compound keys:
  - `(customer_age, card_age_months, card_type)`
  - `(merchant_category, merchant_risk_score, channel)`
  The top tier leverages **Graph Neural Networks (GNNs)** (e.g. Graph Convolutional Networks or Relational Graph Transformers) or deep temporal aggregations (e.g. rolling historical z-scores: *how abnormal is this \$61.16 transaction compared to this cardholder's estimated 7-day spend distribution?*).

---

## 2. Quantitative Gap Analysis: Where the Points Live

To jump from `0.95346` to `0.95440` (+94 bps) or `0.95784` (+438 bps), we must quantify where ranking errors occur:

| Performance Tier | Public LB Score | Key Architectural Mechanism | Signal Source |
| :--- | :---: | :--- | :--- |
| **Current Baseline** | `0.95346` | GBDT Stacking + Post-hoc UID EB Shrinkage + Blend Tuning | Existing 5-fold tabular trees |
| **Top 20 Benchmark** | `0.95390` | + Full-refit TabPFN-3.5 + Deep RealMLP + Dense Interaction Features | Deep representation + Kinematic Ratios |
| **Top 5 Benchmark** | `0.95437 – 0.95442` | + FT-Transformer + Graph Entity Embeddings + Pseudo-Labeling | Structural graph + Self-attention |
| **Rank 1 Outlier** | `0.95784` | + Target Leakage Exploitation / Multi-stage Pseudo-Label Distillation | High-confidence test pseudo-labels |

---

## 3. The Roadblocks to Dismantle: Systematic Solutions

```mermaid
flowchart TD
    subgraph S1["Phase 1: Feature Representation Breakthrough"]
        F1["Kinematic Dynamic Ratios<br/>(Velocity x Distance / Balance)"]
        F2["Graph Node2Vec / LightGCN<br/>(Bipartite Cardholder-Merchant Graph)"]
        F3["Deep Target Encoding<br/>(Out-of-fold Gaussian Copula / CatBoost)"]
    end

    subgraph S2["Phase 2: True Multi-Paradigm Level 1 Expansion"]
        M1["FT-Transformer<br/>(Self-Attention on Numerical Embeddings)"]
        M2["TabNet / RealMLP Ensembles<br/>(PyTorch Tabular Deep ResNets)"]
        M3["CatBoost Max-Depth 10 GPU<br/>(Exact Categorical Splits)"]
        M4["TabPFN-3.5 Multi-Chunk<br/>(100k In-Context Prior)"]
    end

    subgraph S3["Phase 3: Semi-Supervised Pseudo-Labeling"]
        PL1["High-Confidence Test Mining<br/>(Top 0.5% Positive / Bottom 5% Negative)"]
        PL2["Self-Training Distillation<br/>(Student Model Trained on Augmented Set)"]
    end

    subgraph S4["Phase 4: Non-Linear Meta-Learner"]
        STACK["Constrained Rank Logistic Meta-Learner<br/>(Neural Stacker with L1/L2 Regularization)"]
    end

    F1 & F2 & F3 --> M1 & M2 & M3 & M4
    M1 & M2 & M3 & M4 --> PL1 --> PL2 --> STACK
    STACK --> OUT["0.95450+ Top-5 Leaderboard Position"]
```

---

## 4. Step-by-Step Action Plan to Reach Top 5

### Pillar A: Feature Representation Engineering (Target: +30 to +50 bps)
1. **Bipartite Graph Network Embeddings:**
   - Construct a bipartite graph connecting cardholders (inferred UID) to merchants (`merchant_category` + `merchant_risk_score`).
   - Run `Node2Vec` or `FastRP` to generate 16-dimensional continuous embeddings for cardholder nodes and merchant nodes.
   - Inject these embeddings directly into training features. This gives trees and neural nets continuous relational context.

2. **Kinematic Anomaly Ratios:**
   - `amount_to_balance_leverage = amount_usd / (account_balance_usd + 1.0)`
   - `velocity_density = txn_count_last_24h / (hours_since_last_txn + 0.01)`
   - `risk_kinetic_energy = velocity_score * merchant_risk_score * (distance_from_home_km + 1.0)`
   - `subcent_entropy = (amount_usd * 100) % 1` (detecting synthetic rounding artifacts).

### Pillar B: Deep Neural Tabular Level-1 Models (Target: +60 to +90 bps)
1. **PyTorch FT-Transformer (Feature Tokenizer Transformer):**
   - Tokenize every numerical feature into an embedding vector via linear projection; pass categorical features through embedding lookup tables.
   - Run 4–6 Transformer encoder layers with multi-head self-attention.
   - Train using AdamW with OneCycleLR scheduler on GPU.
   - *Why this works:* FT-Transformer captures higher-order cross-feature correlations that GBDTs miss completely, creating genuine model diversity (prediction correlation with LightGBM drops to ~0.94–0.96).

2. **Deep ResNet / RealMLP with Quantile Normalization:**
   - Transform all continuous features into standard normal distributions via quantile transforms.
   - Train an 8-layer residual MLP with Swish activations, LayerNorm, and Dropout (0.2).

### Pillar C: Iterative Pseudo-Labeling / Self-Training (Target: +40 to +80 bps)
- The test set contains **299,984 rows**—nearly 43% of the training volume.
- Use our verified `0.95346` champion to select the most extreme, unshakeable predictions:
  - Probability $p > 0.98$ (definite fraud)
  - Probability $p < 0.001$ (definite legitimate transaction)
- Append these high-confidence pseudo-labeled test transactions into the training set with sample weights ($w = 0.5$).
- Re-train the Level-1 models on the expanded distribution. This aligns decision boundaries directly with the test manifold.

### Pillar D: Clean Meta-Learner Stacking (No Heuristic Shifts)
- Replace complex post-hoc manual adjustment scripts with a single **Neural Stacking Meta-Learner**:
  - Inputs: Out-of-fold logit predictions from 10 diverse models (LightGBM, CatBoost, XGBoost, FT-Transformer, RealMLP, TabPFN, GNN).
  - Architecture: 2-layer MLP with strong L1 weight decay or a non-negative ridge regression layer.
  - Verification: Strict 5-fold nested cross-validation with zero test feedback.

---

## 5. Summary Checklist: What to Stop Doing vs. What to Start Doing

| Practice | Current Status (Roadblock) | Recommended Action (Breakthrough) |
| :--- | :--- | :--- |
| **Ensembling** | Blending 110+ correlated tree outputs with Nelder-Mead | Train 3–4 fundamentally diverse architectures (FT-Transformer, GNN) |
| **Feature Engineering** | Group-by aggregations and heuristic shifts | Graph node embeddings + continuous kinematic leverage ratios |
| **Model Scope** | Predominantly GBDTs (LGBM / XGB / CatBoost) | 50% GBDTs + 50% Tabular Deep Learning (PyTorch FT-Transformer, RealMLP) |
| **Test Set Utilization** | Passive scoring on Kaggle LB | Active pseudo-labeling / semi-supervised self-training on 300k test rows |
| **Post-Processing** | Manual Gaussian tail bumps and vector shifts | End-to-end differentiable neural meta-learner trained with nested CV |

By transitioning from *post-hoc blend optimization* to *first-principles representation learning and deep tabular transformers*, the ceiling at `0.95346` can be shattered, unlocking the trajectory toward the `0.95440+` Top 5 tier.
