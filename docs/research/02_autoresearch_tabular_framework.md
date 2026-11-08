# Automated Research Framework (AutoResearch) for Tabular Competitions

## 1. Overview & Architecture

The AutoResearch Framework automates the iterative discovery, feature generation, model variation training, and ensembling for Kaggle tabular challenges.

```
+-------------------------------------------------------------+
|                     AutoResearch Loop                       |
+-------------------------------------------------------------+
                              |
       +----------------------+----------------------+
       |                                             |
       v                                             v
[Feature Factory]                             [Model Sandbox]
- Digit Keys (cents, dec)                     - Shallow GBDTs (LGB/CAT/XGB)
- Velocity & Kinetics                         - GLM Residual Boosting
- Joint G-Test Interactions                   - RealMLP / TabNet / EBM
       |                                             |
       +----------------------+----------------------+
                              |
                              v
                   [Cross-Validation Engine]
                   - Stratified 5-Fold Splits
                   - Leak-Free Nested TE
                   - OOF Score Check (AUC)
                              |
                              v
                  [Stacking & Meta-Learner]
                  - Rank Transformation
                  - Power Averaging Grid
                  - Optuna Weight Optimization
                              |
                              v
                   [Guarded Submission Engine]
                   - check_submission.py
                   - check_champion.py
                   - check_secrets.py
                   - Kaggle MCP Upload & Verification
```

---

## 2. Iterative Search & Optimization Protocol

1. **Step 1: Metric Verification Baseline**
   - Ensure OOF predictions have exact matching shape and indices.
   - Establish baseline ROC-AUC across identical 5 folds (`random_state=42`).

2. **Step 2: Candidate Mutation (Feature / Architecture / Blend)**
   - Test one hypothesis per branch/worktree.
   - Never adopt a change without positive delta ($\Delta \text{CV} \ge +0.00005$).

3. **Step 3: Stacking Matrix Construction**
   - Concatenate out-of-fold matrix $\mathbf{Z}_{\text{oof}} \in \mathbb{R}^{N \times M}$ and test matrix $\mathbf{Z}_{\text{test}} \in \mathbb{R}^{K \times M}$.
   - Apply percentile rank transform to each column.

4. **Step 4: Meta-Optimizer**
   - Nelder-Mead or SLSQP optimization on rank blend weights under non-negativity and unit-sum constraints.
