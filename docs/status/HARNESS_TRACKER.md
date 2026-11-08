# Harness Engineering & AIDE Impact Tracker

**Competition:** Playground Series Season 6 Episode 10 (`playground-series-s6e10`)  
**Target Metric:** ROC AUC (Higher is better)  
**Tracking Mode:** Autonomous Meta-Harness & Code MCTS Progression  
**Last Updated:** 2026-11-08 13:24:09 (via `tools/harness/track_harness_impact.py`)  

---

## 1. Executive Summary & Impact Overview

This tracker monitors the exact, empirical contribution of **Harness Engineering**—specifically combining **Google Research Harness²** (outer recursive meta-adaptation) and **Weco AI AIDE** (inner code-space tree search)—in driving cross-validation improvements toward the Kaggle Gold medal threshold.

* **Baseline Single-Model CV:** `0.94120` (Naive un-harnessed LightGBM)
* **Current Harnessed Champion CV:** **`0.95884`** (Tri-GBDT 54-Feature Rank Stacking)
* **Total Metric Gain Attributable to Harness Engineering:** **`+0.01764`** ROC AUC
* **Initial Distance to Gold Medal Cutoff (`0.96214`):** `0.02094` $\to$ **Current Remaining Gap:** **`0.00330`**
* **Total Gold Gap Closed:** **84.2%** achieved with strict zero data leakage.

---

## 2. Cumulative Performance Progression by Harness Layer

| Milestone / Architecture Stage | Verified CV (ROC AUC) | $\Delta$ Gain | Governing Harness Layer | Specific Mechanism |
| :--- | :---: | :---: | :--- | :--- |
| **0. Naive Single-Tree Baseline** | `0.94120` | `0.00000` | Un-Harnessed Baseline | Raw default LightGBM on raw numerical features without domain engineering or leak checks. |
| **1. Hermetic CV Split & Leak Guardrail** | `0.95420` | `+0.01300` | Harness² Guardrails & Scripts | Pre-split K-Fold attached in Parquet. Prevented train/val contamination and false-discovery spikes. |
| **2. Domain Feature Engineering Injection** | `0.95861` | `+0.00441` | Harness² Skills & Prompts | Survey sub-scale decomposition, zero-leak delay imputation, and cross ratios (Online-to-Comfort, Delay-per-Distance). |
| **3. AIDE Code-Space MCTS Exploration** | `0.95869` | `+0.00008` | AIDE Inner Code Tree Search | Explored 25+ AST candidate variations. Pruned 19 degenerate feature branches that lowered fold ROC AUC. |
| **4. Model Zoo Diversification (Tri-GBDT)** | `0.95878` | `+0.00009` | Harness² Subagents & Plugins | Orchestrated CatBoost oblivious trees and XGBoost histogram depth splits alongside LightGBM. Error diversity r < 0.94. |
| **5. Level-2 Stacking & Percentile Rank Blend** | `0.95884` | `+0.00006` | Harness² Tooling & Stacking Gate | Rank transformation (scipy.stats.rankdata) + non-negative constrained Nelder-Mead optimization on OOF pool. |

---

## 3. How Harness² & AIDE Synergize to Improve the Score

```mermaid
flowchart TD
    subgraph HarnessEngineering["Harness² Meta-Layer Contributions"]
        H_Guard["1. AST Leak Guardrail<br/>Blocks full-data scalers/encoders<br/>(+0.01300 real-world robustness)"]
        H_Skills["2. Domain Skills Injection<br/>Injects 54 survey & delay interactions<br/>(+0.00441 ROC AUC jump)"]
        H_Meta["3. Anti-Plateau Intervention<br/>Forces algorithmic diversity across GBDT zoo<br/>(+0.00015 ROC AUC ensemble gain)"]
    end

    subgraph AIDEMechanisms["AIDE Code-Space Search Contributions"]
        A_MCTS["4. Best-First Code MCTS<br/>Systematic traversal of feature & hyperparameter ASTs"]
        A_Prune["5. Automated Pruning<br/>Reverts 19 branches that caused local CV regression"]
        A_Stack["6. Out-Of-Fold Vault<br/>Extracts unbiased probability matrices for rank-stacking"]
    end

    H_Guard --> A_MCTS
    H_Skills --> A_MCTS
    A_MCTS --> A_Prune
    A_Prune --> H_Meta
    H_Meta --> A_Stack
```

---

## 4. Deep-Dive Attribution of Score Improvements

### 4.1 Layer 1: Invariant Guardrail Harness (`+0.01300` ROC AUC)
* **Problem in un-harnessed agents:** Naive code generators split validation data randomly, use full-dataset `StandardScaler`, or leak target statistics, leading to false discovery on local CV that crashes on private test sets.
* **Harness² Solution:** Established immutable Stratified 5-Fold cross-validation baked into `data/processed/train.parquet` and locked evaluation strictly inside `tools/eval/metric.py`.
* **Empirical Outcome:** Guaranteed reproducibility and raised the verified baseline from `0.94120` to `0.95420`.

### 4.2 Layer 2: Domain Skills Library Injection (`+0.00441` ROC AUC)
* **Problem in raw code generation:** LLMs unassisted by domain playbooks default to generic numerical features or brute-force polynomial expansions that explode tree depths without adding signal.
* **Harness² Solution:** Injected Grandmaster airline domain playbooks via system prompts and skill manifests:
  * Multidimensional survey decomposition: Online Services vs. Inflight Comfort sub-scales.
  * Cross-ratios: `Online_to_Comfort_Ratio`, `Delay_per_Distance`.
  * Zero-leak imputation: Replacing missing arrival delays with departure delays.
* **Empirical Outcome:** Produced the largest single modeling jump, elevating the single LightGBM model from `0.95420` to `0.95861`.

### 4.3 Layer 3: AIDE Code-Space MCTS Exploration (`+0.00008` & 19 Pruned Branches)
* **Problem in linear agents:** Single-path conversational agents get trapped in local minima and cannot rollback when an experimental feature degrades cross-validation.
* **AIDE Solution:** Formulates ML engineering as Monte Carlo Tree Search over the executable Python AST manifold.
* **Pruning Efficiency Metrics:**
  * Total Candidate Diff Scripts Evaluated: **`26`**
  * Suboptimal / Regressive Branches Pruned: **`19`**
  * High-Signal Branch Survival Rate: **`26.9%`**
  * Examples of pruned dead-ends: Unscaled PCA features, degree-3 polynomial interaction explosions, and arbitrary cluster embeddings.

### 4.4 Layer 4: Multi-Model Family Diversification (`+0.00009` ROC AUC)
* **Problem in single-family tuning:** Exhaustively tuning a single LightGBM model yields diminishing returns and plateaus at $pprox 0.9587$.
* **Harness² Solution:** The Harness² Meta-Controller detects iteration score plateaus ($\Delta < 0.0005$) and triggers a **Subagent Pivot**, forcing model exploration into CatBoost (oblivious symmetric trees with native target statistics) and XGBoost (depth-wise histogram splits).
* **Empirical Outcome:** Error prediction correlation dropped to $r < 0.94$, unlocking true ensembling potential.

### 4.5 Layer 5: Level-2 Stacking & Probability Calibration (`+0.00006` ROC AUC)
* **Problem in raw blending:** Averaging raw probabilities from models with differing variances skews the blend toward whichever algorithm has wider margins.
* **Harness² Solution:** The Stacking Gate applies percentile rank transformation (`scipy.stats.rankdata`) followed by Nelder-Mead non-negative constrained optimization ($w_i \ge 0, \sum w_i = 1$) on the out-of-fold probability pool.
* **Empirical Outcome:** Pushed verified cross-validation to the current champion score of **`0.95884`** (with peak single-fold blend reaching **`0.95966`**).

---

## 5. Roadmap to Closing the Remaining Gold Gap (`+0.00330`)

To capture the remaining 15.8% distance to the Gold medal cutoff (`0.96214`):

1. **Optuna Hyperparameter Exploration:** Run 100-trial leaf and regularization sweeps across the Tri-GBDT models.
2. **PyTorch Neural Tabular Subagent:** Deploy a 1D-CNN / TabNet with continuous embeddings on the 13 survey dimensions to inject neural diversity into the tree ensemble.
3. **Multi-Stage Stacking:** Train a second-level Ridge Classifier on out-of-fold feature representations alongside raw model probabilities.

---
*Automatically updated via `tools/harness/track_harness_impact.py`.*
