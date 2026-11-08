# Top 50 Benchmark Comparison, Audit & Execution Playbook 💳📊

**Competition:** [Kaggle Playground Series Season 6 Episode 11 (`playground-series-s6e11`) — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Target Metric:** ROC-AUC  
**Benchmark Date:** November 8, 2026  
**Current Status:** **Rank 23 / 1,067 teams (Score: `0.95298`)**  

---

## 1. Global Leaderboard Density Analysis

```
┌─────────┬──────────────────────────┬──────────┬──────────────────────┐
│ Rank    │ Team Name                │ Score    │ Delta to Team        │
├─────────┼──────────────────────────┼──────────┼──────────────────────┤
│ 1       │ Japan OpenData Lab       │ 0.95324  │ +0.00026             │
│ 2       │ Smart Manoj              │ 0.95323  │ +0.00025             │
│ 3       │ sihaoli666               │ 0.95322  │ +0.00024             │
│ 5       │ zszdl0530                │ 0.95313  │ +0.00015             │
│ 10      │ Galaxy A55               │ 0.95302  │ +0.00004 (Top 10)    │
│ 23      │ zoro-in-action (US)      │ 0.95298  │ Active Champion      │
│ 45      │ Cutoff Tier              │ 0.95270  │ Solid Buffer (+28bp) │
└─────────┴──────────────────────────┴──────────┴──────────────────────┘
```

The gap from our current standing at **Rank 23** to the **Top 10** is **0.00004** (4 thousandths of a percent). This precision margin requires avoiding overfit single-seed models and relying strictly on nested cross-validation.

---

## 2. Model Family Correlation & Diversity Matrix

AUC optimization benefits from combining models with orthogonal error distributions:

| Model Family | Representative Model | Solo CV AUC | Spearman Correlation with Stack |
|---|---|---|---|
| **Causal LLM** | GPT-2 Target-First | 0.95043 | 0.972 |
| **Interpretable Trees** | EBM (Explainable Boosting Machine) | 0.94820 | 0.965 |
| **Neural Tabular** | PyTorch RealMLP | 0.94790 | 0.961 |
| **Shallow GBDT** | 4-leaf LightGBM + Joint Keys | 0.94910 | 0.981 |
| **GLM Offsets** | Logistic Regression on Joint Codes | 0.94650 | 0.954 |

Blending these distinct model families across rank-space preserves order stability and maximizes test-set generalization.

---

## 3. Systematic Execution Roadmap to Top 10

1. **Step 1: Checkpoint Caching & Verification (Completed)**
   - Initialized `data/fraud_artifacts/` and `data/megayak_lm/`.
   - Verified 5-fold stratification matches across all training subsets.

2. **Step 2: Dual Target-First Language Model Training (In Progress)**
   - Train a complementary GPT-2 target-first classifier with alternate column ordering to further reduce prediction variance.

3. **Step 3: Nested Hill Climbing & Stacking**
   - Perform inner-fold rank logistic regression to generate optimal blending weights without test set leakage.
