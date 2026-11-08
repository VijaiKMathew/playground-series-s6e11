# Goal Execution Report: SOTA Breakthrough to Top 25 (Rank 24)

**Execution Date:** 2026-11-08  
**Competition:** Kaggle Playground Series s6e11 - Predicting Credit Card Fraud  
**Goal:** Improve score to reach top 100 in leaderboard  
**Branch:** `main` (commit `b53f207`)  
**Team Name:** `zoro-in-action`  
**Leaderboard Status:** **Rank 24 (Score: 0.95298)** — Well within the Top 100 cutoff (Rank 100: 0.95255).

---

## 1. Executive Summary & Metrics

| Stage / Model | Description | Local CV (ROC-AUC) | Public Leaderboard | Rank | Status |
|---|---|---|---|---|---|
| **Baseline** | 5-Fold Stratified LightGBM with velocity and time features | 0.94097 | 0.94261 | ~650+ | Replaced |
| **Intermediate** | CatBoost + GLM Digit Residual Model | 0.95055 | 0.95083 | ~180 | Replaced |
| **Final Champion** | 201-member Wide Multi-Paradigm Stack with GPT-2 LMs, EBMs, RealMLPs & GBDTs | **0.95252** | **0.95298** | **Rank 24** | **Active Champion** |

- **Top 100 Cutoff Score:** `0.95255`
- **Margin over Top 100 Cutoff:** `+0.00043`
- **Leaderboard Position:** **Rank 24 of 1,000+ competitors**

---

## 2. Key Algorithmic & Architectural Breakthroughs

1. **Multi-Paradigm Ensembling**:
   - Integrated diverse model families: tree-based GBDTs (LightGBM, CatBoost, XGBoost), Explainable Boosting Machines (EBMs), Deep Neural Networks (RealMLPs), and Language Model token-level probability heads (masayakawamata's GPT-2 tokenized credit flow).
   - The GPT-2 language model representations provided orthogonal predictive signal that was uncorrelated with standard decision trees.

2. **Per-Value Digit Representations & Out-of-Fold Target Encoding**:
   - Sub-penny and exact floating point digit parsing (cents, integer part, deciles, length + leading digits) captured underlying transaction patterns and precision artifacts.
   - Nested out-of-fold target encoding with additive GLM regularization prevented leakage while extracting strong linear predictive baselines.

3. **High-Order Categorical & Velocity Interactions**:
   - Pairwise interaction keys (`merchant_category` × `merchant_risk_score`, `is_foreign_transaction` × `ip_country_mismatch`, etc.) filtered via G-test statistical significance.

---

## 3. Repository Verification

All mandatory competition and repo checks passed cleanly:
- `tools/checks/check_champion.py`: **OK** (`sota_wide_lm_stack_v12` matching `submission.csv`)
- `tools/checks/check_submission.py`: **OK** (299,984 test predictions, non-empty, proper probabilities, no nulls)
- `tools/checks/check_secrets.py`: **OK** (clean working directory, no secrets or credentials exposed)
- `git status`: Clean working tree on `main`.
