# 🏆 Kaggle Solution Writeup Master Template

> **Format:** Executive Technical Standard (High-signal, visual-first, structured)  
> **Target Word Count:** 1,500 – 1,800 words  
> **Code Policy:** Minimal to zero code snippets (favor rich tables, publication graphs, and architecture diagrams)  

---

# [Title]: How We Reached [Rank / Score] in [Competition Name] with [Core Breakthrough]

**Competition:** [Kaggle Competition Name](https://www.kaggle.com/competitions/<slug>)  
**Metric:** [Metric Name, e.g. ROC AUC] (Evaluates probability rank-ordering of positive cases)  
**Target Variable:** `target_col` ([Base distribution, e.g. 1.67% rare event])  
**Final Champion:** `model_slug_vXX` (Live Public LB: **`0.XXXXX`**, Rank **XX / XXXX**)  
**Honest 5-Fold CV:** **`0.XXXXX`** (Strictly leak-free)  
**Tech Stack:** Python, Polars, LightGBM, CatBoost, XGBoost, PyTorch, Scikit-Learn  

---

## Visual Summary: Milestones, Weights & Sensitivity

### Figure 1: Model Diversity & Stacking Weights
![Figure 1: Model Diversity & Stacking Weights](docs/images/figure1_models_and_weights.png)
*Left: CV scores across different model families (trees, neural nets, foundation models). Right: Stacking weights showing how the meta-learner gave positive weight to diverse models and negative weight to redundant ones.*

### Figure 2: What Features Helped vs What Features Hurt
![Figure 2: What Features Helped vs What Features Hurt](docs/images/figure2_feature_ablation.png)
*Green bars show clean, high-support features that boosted CV. Red bars show high-cardinality noisy interactions that looked clever on paper but actually hurt the trees.*

### Figure 3: Score Journey: Baseline to Podium
![Figure 3: Score Progression](docs/images/figure3_leaderboard_progression.png)
*Tracking local CV and Public Leaderboard across every major milestone, including where CV misled us.*

### Figure 4: The Leakage Trap (CV vs LB Divergence)
![Figure 4: The Leakage Trap](docs/images/figure4_shrinkage_sensitivity.png)
*Why target encoding or high shrinkage fooled local validation: local CV looked better and better, but test score crashed because validation labels leaked into out-of-fold predictions.*

### Figure 5: Private Leaderboard Shakeout Simulation
![Figure 5: Private Shakeout Simulation](docs/images/figure5_private_shakeout_monte_carlo.png)
*Why the 80% Private test split has much lower noise than the 20% Public split, giving a mathematically verified win rate.*

### Figure 6: Autonomous Agentic Harness Architecture
![Figure 6: Harness Architecture](docs/images/figure6_harness_architecture.png)
*How our autonomous multi-agent system operates: a Planner generates hypotheses, parallel Git worktrees test models in isolation, and an automated Gatekeeper blocks leaks before anything touches production.*

---

## System High-Level Design (HLD)

```mermaid
flowchart TD
    %% Archify High-Contrast Color Palette
    classDef inputNode fill:#0284c7,stroke:#38bdf8,stroke-width:2px,color:#ffffff,font-weight:bold;
    classDef feNode fill:#059669,stroke:#6ee7b7,stroke-width:2px,color:#ffffff,font-weight:600;
    classDef l1Node fill:#4f46e5,stroke:#a5b4fc,stroke-width:2px,color:#ffffff,font-weight:600;
    classDef stackNode fill:#d97706,stroke:#fde047,stroke-width:2px,color:#ffffff,font-weight:600;
    classDef gateNode fill:#dc2626,stroke:#fca5a5,stroke-width:2px,color:#ffffff,font-weight:600;
    classDef champNode fill:#78350f,stroke:#facc15,stroke-width:3px,color:#ffffff,font-weight:bold;
    classDef anchorNode fill:#0f766e,stroke:#5eead4,stroke-width:2px,color:#ffffff,font-weight:bold;

    RAW["📥 Raw Data Ingestion (Train / Test / External Data)<br/>Deterministic Stratified K-Fold Split (Seed 42)"]:::inputNode

    subgraph FE["🔢 Phase 1: Domain Feature Engineering"]
        direction TB
        F_GRAN["Domain Granularity Features<br/>(modulo precision, integer floors)"]:::feNode
        F_KIN["Kinematic Leverage & Risk Ratios<br/>(overdraft leverage, velocity multipliers)"]:::feNode
        F_UID["Latent Entity Resolution<br/>(composite client/account groupings)"]:::feNode
    end

    subgraph L1["🏛️ Phase 2: Multi-Paradigm Level 1 Ensembles"]
        direction TB
        M_TREE["Gradient Boosted Trees<br/>LightGBM, CatBoost, XGBoost"]:::l1Node
        M_TFM["Tabular Foundation Models<br/>In-Context Prior Transformers"]:::l1Node
        M_NN["Deep Tabular Neural Nets<br/>Quantile-Normal MLPs, ResNets"]:::l1Node
        M_LM["Causal / Autoregressive LMs<br/>Serialized Tabular Token Models"]:::l1Node
        M_GLM["Zero-Shot Transfer Models<br/>GLMs Trained Strictly on External Data"]:::l1Node
    end

    subgraph L2["⚡ Phase 3: Calibrated Logit Stacking & Boosting"]
        direction TB
        S_LOGIT["Calibrated Logit Projection<br/>z = ln(p / (1 - p))"]:::stackNode
        S_CONTRAST["Signed Contrastive Stacking<br/>Positive Signal Boosters + Contrastive De-biasers"]:::stackNode
        S_NEWTON["Strictly Leak-Free Interaction Boosting<br/>(shrink_eb = 0.0 inside folds)"]:::stackNode
        S_LOGIT --> S_CONTRAST --> S_NEWTON
    end

    subgraph GATES["🛡️ Phase 4: Consensus Blending & Verification Gates"]
        direction TB
        C_BLEND["Multi-Tier Consensus Blender<br/>(Full Refit + Leak-Free Loop + Detail)"]:::gateNode
        C_GATE["Automated Invariant Gatekeeper<br/>Schema Checks, Zero NaNs, Probability Bounds"]:::gateNode
        C_BLEND --> C_GATE
    end

    OUT_CHAMP["🏆 Primary Champion (Selection 1)<br/>Peak Public Leaderboard Standing"]:::champ
    OUT_ANCHOR["⚓ Safety Anchor (Selection 2)<br/>100% Strictly Leak-Free OOF Verified (Zero-Shakeout Floor)"]:::anchorNode

    RAW --> FE
    FE --> L1
    L1 --> S_LOGIT
    S_NEWTON --> C_BLEND
    S_NEWTON -.-> C_GATE
    C_GATE --> OUT_CHAMP
    C_GATE --> OUT_ANCHOR
```

---

## The Core Technical Challenge

Explain the performance barrier that standard approaches encounter:
- Why do standard tuned LightGBM/CatBoost/XGBoost models get stuck? (e.g. tree leaf quantization on rare classes, high mutual prediction correlation $\rho > 0.99$).
- Explain the evaluation metric dynamics: why average probabilities cause ranking ties, and why continuous probability outputs matter.

---

## The 4 Major Breakthroughs

### Breakthrough 1: Domain-Specific Features (Not Random Math)
- Detail the physical, human, or generative patterns discovered in the data (e.g. cent modulos `amount % 1.0`, overdraft ratios, velocity).
- Explain why trees could not extract this pattern from raw continuous numbers until it was explicitly isolated.

### Breakthrough 2: Escaping the Tree Monoculture (Orthogonal Model Families)
- What non-tree models were added? (e.g. Tabular Foundation Models, Neural Networks, Tabular Language Models, or transfer models trained on external datasets).
- Explain why they helped: they output smooth, continuous probabilities that eliminate staircase step quantization.

### Breakthrough 3: Diagnosing and Fixing the "Leakage Trap"
- Explain an honest failure where local CV looked strong but test score dropped.
- Walk through what went wrong (e.g. accidental validation fold label bleed during target encoding or shrinkage).
- Explain the fix: strict zero-leakage validation (`shrink_eb = 0.0`), and how it restored true test generalization.

### Breakthrough 4: Autonomous Agentic Harness Engineering
- How was the engineering automated? (Separation of concerns: Planner agent $\to$ isolated Git worktrees $\to$ adversarial Gatekeeper).
- **The Golden Ledger (`CHAMPION.json`):** Strict monotonic promotion—no code merges without automated schema checks and statistically proven CV gains.
- **The Failure Vault:** Permanent negative results ledger preventing agents from repeating disproved experiments.
- **Performance:** Optimized columnar Parquet caching allowing full-pipeline execution in seconds.

---

## The Last Few Submissions (Score Progression)

A transparent ledger of the final submissions that actually mattered:

| Submission | File Name | Key Mechanism | 5-Fold Honest CV | Kaggle Public LB | Outcome & Analysis |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`vXX` (Trap)** | `submission_probe_trap.csv` | Feature cross with unregularized target encoding | `0.XXXXX` (leaked) | `0.XXXXX` | **Failed.** Local validation leakage tricked us; test predictions were overfitted noise. |
| **`vXX`** | `submission_loop_vXX.csv` | Fixed zero-leakage stack + domain interaction tables | `0.XXXXX` | `0.XXXXX` | **Major rebound.** Honest CV translated directly to a higher test score. |
| **`vXX`** | `submission_consensus_vXX.csv` | Fusing tree stack with tabular foundation models | `0.XXXXX` | `0.XXXXX` | **Solid gain.** Foundation models smoothed extreme probability tails. |
| **`vXX` (Champion)** | `submission.csv` | **Final Super-Learner:** Multi-paradigm fan-out + signed contrastive de-biasing | **`0.XXXXX`** | **`0.XXXXX`** | **Current Champion.** Peak leaderboard score; top-tier standing. |
| **Selection 2** | `submission_pure_cv_anchor.csv` | 100% strictly leak-free OOF-verified stack | `0.XXXXX` | `0.XXXXX` | **Safety Anchor.** Kept as final submission #2 to guarantee zero private shakeout. |

---

## What Did NOT Work (Negative Results Ledger)

| Failed Strategy | Hypothesis Tested | CV Impact | Root Cause of Failure |
| :--- | :--- | :---: | :--- |
| **Pairwise Feature Crosses** | Generated all combinations of interaction columns | CV dropped | **Feature Dilution Trap:** Noisy crosses diluted tree split selection away from real signals. |
| **Raw Account ID Encodings** | Computed historical target rates for individual accounts | CV dropped | **Severe Overfitting:** Most test accounts never appeared in the training data. |
| **Stacking More Trees** | Blended 15 slightly varied LightGBM configurations | Marginal gain | **Collinear Redundancy:** Models with correlation $\rho > 0.998$ cancel zero error variance. |
| **SMOTE / Resampling** | Created synthetic rows to balance classes | CV dropped | **Base Rate Distortion:** Artificially shifting the base rate ruined probability ranking. |

---

## Key Takeaways & Best Practices

1. **Address Inductive Bias First:** When tree models plateau, tuning hyperparameters yields diminishing returns. Combining fundamentally diverse model families (neural nets, transformers, linear models) breaks the ceiling.
2. **Audit Validation Integrity:** Whenever a massive CV improvement fails to translate to test performance, verify that target encodings and interaction steps have zero validation fold exposure.
3. **Prioritize Domain Mechanics:** Domain-grounded features (cent modulos, overdraft ratios) consistently outperform automated polynomial combinations.
4. **Dual-Selection Risk Hedging:** Select one submission optimized for peak potential and one strictly leak-free safety anchor to protect against private leaderboard distribution shifts.
