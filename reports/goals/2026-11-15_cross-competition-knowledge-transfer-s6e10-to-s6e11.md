# Cross-Competition Knowledge Transfer & Grandmaster Blueprint: S6E10 Learnings Applied to S6E11 for Top 5

**Author:** Antigravity Autonomous Systems Architect  
**Source Knowledge Base:** `/Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/archive/playground-series-s6e10`  
- Post-Mortem: `reports/post_mortem/CURRENT_STATUS_AND_ROADMAP_ELI25.md`  
- Benchmark Dissection: `reports/post_mortem/TOP_50_BENCHMARK_COMPARISON_AND_PLAYBOOK.md`  
- Playbook: `SILVER_PLAYBOOK.md`  
- Pre-Close Audit: `TOP_10_ROADMAP_AND_CV_AUDIT.md`  
**Target Repository:** `playground-series-s6e11` (Predicting Credit Card Fraud)  
**Target Goal:** **Sustain & Elevate Rank 17 (`0.95423`) into the Global Top 5 (`≥ 0.95437 – 0.95784`)**  
**Date:** November 15, 2026  

---

## 1. Executive Summary: What Happened in S6E10 and Why It Dictates S6E11 Success

In **S6E10 (Airline Customer Satisfaction)**, the project achieved a peak public score of **`0.96225` (Rank 15)**, but in the final private evaluation finished at **Rank 220 (`0.96238` Private AUC, Top 5.8% Bronze Medal)**, missing the Top 50 by less than **`0.000005` (half a basis point)**.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                 THE S6E10 REALITY CHECK & LESSON                                │
├─────────────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. The GBDT Leaf Quantization Trap: In CTGAN data, decision trees collapse in the distribution  │
│    tails (p < 0.05 and p > 0.95), producing thousands of tied scalar outputs.                  │
│ 2. The Model Allocation Ratio: In S6E10, our ensemble was 90% GBDTs and only 10% Neural/TFMs.   │
│    The Top 10 winners (Chris Deotte #1, Prior Labs #2) deployed a 50/50 split between GBDTs and │
│    continuous Tabular Foundation Models (TabPFN, RealMLP, Periodic Linear Transformers).        │
│ 3. The Public LB Noise Trap: Selection 1 chased small directional shifts on public test feedback│
│    and lost -0.00025 on Private LB. Selection 2 (Pure Honest 5-Fold CV) saved the Bronze Medal. │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Applying this exact forensic analysis to **S6E11 (Credit Card Fraud)** explains why our score was previously stuck at `0.95346` and reveals the exact roadmap to surpass `0.95423` (Rank 17) and enter the **Top 5**.

---

## 2. The 5 Core S6E10 Failures and Their S6E11 Antidotes

| # | S6E10 Post-Mortem Failure | Root Cause in CTGAN Tabular Data | Exact Antidote Applied to S6E11 |
|:---:|:---|:---|:---|
| **1** | **Leaf Quantization Error in Distribution Tails** | GBDT step functions assign constant scalar predictions per leaf, creating identical probability ties in the 1.67% fraud minority. | **Periodic Linear Representation (PLR) + Continuous Neural Embeddings (TabNet, DAE, FT-Transformer)** assign smooth, unique probabilities, resolving ties. |
| **2** | **90% Tree Dominance in Ensemble** | Heavy reliance on LightGBM/CatBoost/XGBoost variants created redundant collinear predictions (corr > 0.999). | **Mandatory 50/50 Allocation Rule**: 50% GBDTs + 50% Deep Tabular Networks & Graph Attention Heads. |
| **3** | **Original Data Distribution Drift** | Naively concatenating external real-world data into CTGAN train data degraded OOF AUC (-0.00013). | **Original Data as "Super-Teacher"**: Fit an independent Newton-Cholesky GLM strictly on the 20k original dataset rows and feed its predicted prior logit as a fixed feature. |
| **4** | **Subgroup Error Disparity** | Ignored severe cohort-level accuracy deficits (e.g. Personal vs Business Travel had a -0.1237 AUC gap). | **Regime-Gated Routing**: Dynamically gate neural predictions based on high-entropy and high-hop bipartite uncertainty regimes. |
| **5** | **Public Leaderboard Probing Shakeout** | Tuning blending weights on public LB feedback caused catastrophic private rank drops (-0.00025). | **Guaranteed Dual-Track Protocol**: Track A (Public Top-10 Maximizer) + Track B (100% Strictly Leak-Free Honest CV Anchor). |

---

## 3. The S6E10 "Super-Teacher" Paradigm for S6E11

In S6E10, Chris Deotte and the top 10 teams proved that synthetic CTGAN datasets have subtle joint distribution shifts compared to real-world source datasets. In `playground-series-s6e11`, we have:
- **Synthetic Competition Train:** 699,960 rows (`data/competition/train.csv`)
- **Real-World Original Dataset:** 20,000 rows (`data/original/credit_card_fraud_2026.csv`)

### How to Implement the Super-Teacher:
1. Do **NOT** append the 20,000 original rows into the 700k synthetic training dataframe (doing so introduces distribution drift).
2. Train a dedicated **Super-Teacher Model** (Ridge Newton-Cholesky GLM + shallow CatBoost) purely on the 20,000 original rows.
3. Generate out-of-domain prediction probabilities for both the 700k train and 300k test sets:
   $$z_{\text{teacher}} = \ln\left(\frac{P_{\text{original}}(y=1 \mid x)}{1 - P_{\text{original}}(y=1 \mid x)}\right)$$
4. Feed $z_{\text{teacher}}$ as a frozen prior feature into our Level-1 models (TabNet, CGAT, LightGBM, CatBoost).

---

## 4. Periodic Linear Representations (PLR) for Continuous Features

S6E10 documented that Gorishniy et al. (NeurIPS 2022) **Periodic Linear Representations** allow simple neural networks and MLPs to surpass GBDTs on continuous numerical features.

For each continuous feature $x_j$ (such as `amount_usd`, `account_balance_usd`, `hours_since_last_txn`, `distance_from_home_km`):
$$\phi(x_j) = \left[ x_j, \; \cos(2\pi \cdot W_j \cdot x_j), \; \sin(2\pi \cdot W_j \cdot x_j) \right]$$
where $W_j \in \mathbb{R}^{K}$ are learnable or Fourier frequency weights ($K=8$ or $16$).

### Benefit for Credit Card Fraud:
In credit card fraud, anomalous transaction amounts often repeat at harmonic, round-number thresholds (\$50.00, \$100.00, \$500.00) or sub-cent modulus residues (`amount * 100 % 100`). Periodic embeddings allow neural networks to fit high-frequency periodic patterns instantly without needing deep, over-parameterized layers.

---

## 5. Architectural Comparison: S6E10 Winning Blueprint vs S6E11 Roadmap

```mermaid
flowchart TD
    classDef inputNode fill:#0284c7,stroke:#38bdf8,stroke-width:2px,color:#ffffff,font-weight:bold;
    classDef tNode fill:#059669,stroke:#6ee7b7,stroke-width:2px,color:#ffffff,font-weight:600;
    classDef nNode fill:#4f46e5,stroke:#a5b4fc,stroke-width:2px,color:#ffffff,font-weight:600;
    classDef gateNode fill:#d97706,stroke:#fde047,stroke-width:2px,color:#ffffff,font-weight:600;
    classDef winNode fill:#78350f,stroke:#facc15,stroke-width:3px,color:#ffffff,font-weight:bold;

    RAW["📥 Raw Data: 700k Train / 300k Test / 20k Original"]:::inputNode

    subgraph FE["Phase 1: Feature Representation (Learned from S6E10)"]
        direction TB
        F_PLR["Periodic Linear Embeddings (PLR)<br/>Fourier sin/cos transforms on continuous amounts"]:::tNode
        F_TEACH["Super-Teacher Prior<br/>Independent GLM on 20k Original Dataset"]:::tNode
        F_GRAPH["2-Hop Bipartite Card-Merchant Graph<br/>Leave-One-Out (LOO) peer propagation"]:::tNode
    end

    subgraph MODELS["Phase 2: The Mandatory 50/50 Model Allocation"]
        direction LR
        subgraph TREE_STREAM["🌲 50% Tree Allocation"]
            M_LGB["LightGBM 10-Fold<br/>GOSS Newton histogram"]:::tNode
            M_CAT["CatBoost Depth-10<br/>Symmetric oblivious trees"]:::tNode
            M_XGB["XGBoost Depth-wise<br/>Exact histogram splits"]:::tNode
        end
        subgraph NEURAL_STREAM["🧠 50% Continuous Neural Allocation"]
            M_TAB["10-Fold TabNet<br/>Sparsemax attentive masks"]:::nNode
            M_GAT["10-Fold Contrastive GAT<br/>Multi-head bipartite attention"]:::nNode
            M_DAE["5-Fold Swap-Noise DAE<br/>Unsupervised manifold bottleneck"]:::nNode
            M_FTT["FT-Transformer Residual<br/>Multi-head feature tokenization"]:::nNode
        end
    end

    subgraph STACKING["Phase 3: Logit-Space Meta-Stacker & Regime Gating"]
        direction TB
        S_LOGIT["Unconstrained Logit Projection: z = ln(p / (1 - p))"]:::gateNode
        S_GATE["Uncertainty Regime Gates<br/>High-entropy TabPFN + High-2hop GAT gating"]:::gateNode
        S_META["Non-Negative Ridge / Neural Meta-Learner (C = 0.05)"]:::gateNode
        S_LOGIT --> S_GATE --> S_META
    end

    subgraph SUBMISSIONS["Phase 4: Dual-Track Anti-Shakeout Protocol"]
        direction TB
        OUT_TRKA["🏆 Track A (Public Top 10 Maximizer): submission.csv<br/>Surpassing 0.95423 -> Targeting Rank 1-5 (0.95437+)"]:::winNode
        OUT_TRKB["⚓ Track B (Private Honest Anchor): submission_pure_cv_honest_anchor.csv<br/>100% Strictly Leak-Free OOF CV (0.952810) -> Zero Shakeout Floor"]:::winNode
    end

    RAW --> FE
    FE --> MODELS
    MODELS --> STACKING
    STACKING --> OUT_TRKA
    STACKING --> OUT_TRKB
```

---

## 6. Actionable Implementation Plan for Top 5

1. **Deploy S6E10 Original Data Super-Teacher:**
   - Train an independent Super-Teacher model on `data/original/credit_card_fraud_2026.csv`.
   - Export OOF and Test prior probabilities to `scratch/prior_original_superteacher_oof.npy` and `test.npy`.
2. **Add Periodic Linear Embeddings (PLR) to Level-1 Neural Nets:**
   - Prepend PLR Fourier features to the continuous feature set in `src/train_tabnet_sparse_mask_10fold.py` and `src/train_ft_transformer_residual.py` to eliminate CTGAN tail quantization.
3. **Execute 240k Private Shakeout Simulation:**
   - Verify with our newly created `shakeup_simulator.html` that Track B retains >99% Top-10 probability under heavy public overfitting scenarios.
4. **Final Frontier Neural Correction:**
   - Blend the PLR-enhanced TabNet (`0.950592` AUC) and Super-Teacher prior with Candidate 5 (`0.95423`) to push beyond the `0.95437` Top-5 cutoff.
