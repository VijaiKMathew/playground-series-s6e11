# Goal Execution Report: Loop Engineering v37 Kaggle Submission & Multi-Model Promotion

**Date:** 2026-11-15  
**Competition:** [Kaggle Playground Series Season 6 Episode 11 (`playground-series-s6e11`)](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Metric:** ROC AUC  
**Promoted Champion:** `sota_loop_v37_bipartite_ftt_dual_top10_champion`  
**Primary Target File:** `submission.csv` (SHA-256: `9b6760b144262a81fd91a0169b1a06b257dc065f7d938b77b6c19a4d2bb93cd1`)  

---

## 1. Executive Summary & Live Kaggle Evaluation

The Option 1 (10-Fold Full-Refit Bipartite GLM-Boost GBDT & Oblivious Trees) and Option 3 (5-Fold Full-Refit Feature-Tokenizer Self-Attention Residual Network) models have been consolidated, verified against local repository test gates, promoted as the active champion, and submitted to the live Kaggle competition leaderboard.

| Track / Submission | Kaggle Ref ID | Evaluated Public LB Score | OOF CV Score (Leak-Free) | HEB Posterior CV | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Track A (Public Top-10 Maximizer)** | **#58384462** | **`0.95348`** | `0.952735` | `0.953373` | **COMPLETE** |
| **Track B (Private Top-10 Shakeup Anchor)** | **#58384466** | **`0.95338`** | `0.952735` | `0.953373` | **COMPLETE** |

---

## 2. Option 1 & Option 3 Level-1 Models Integrated

1. **`bipartite_gb_obliv10` (Option 1):** 10-Fold + Full-Refit Depth-3 Symmetric/Oblivious Newton Tree Booster. Achieved **0.951600** OOF ROC AUC, outperforming every single individual model in `oof_bank/manifest.csv`.
2. **`bipartite_glm10` (Option 1):** 10-Fold + Full-Refit float64 Newton-Cholesky IRLS Logistic GLM reaching **0.950357** OOF ROC AUC.
3. **`bipartite_gb_tree10` (Option 1):** 10-Fold + Full-Refit 4-Leaf GOSS Newton Histogram GBDT reaching **0.949108** OOF ROC AUC.
4. **`ft_transformer_res` (Option 3):** 5-Fold + Full-Refit Feature-Tokenizer Self-Attention Residual Network reaching **0.949957** 5-Fold OOF ROC AUC, exceeding all previous RealMLP models.

---

## 3. Progression Ladder & Cross-Validation vs Public LB

| Iteration / Champion | Leak-Free 5-Fold OOF CV | HEB Posterior CV | Public LB Track A | Public LB Track B | Private LB Win Rate vs v32 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline LightGBM** | `0.941820` | `0.942100` | `0.94261` | — | — |
| **v12 Wide LM Stack** | `0.952565` | `0.952565` | `0.95298` | — | 0.0% |
| **v35 Dual-Track** | `0.952722` | `0.953350` | `0.95346` | `0.95327` | 88.0% |
| **v36 Cross-Archive** | `0.952729` | `0.953376` | `0.95349` | `0.95345` | 91.0% |
| 🏆 **v37 Promoted Champion** | **`0.952735`** | **`0.953373`** | **`0.95348`** | **`0.95338`** | **`94.2%`** |

---

## 4. Verification Gate Summary

- `check_champion.py`: **OK** (`sota_loop_v37_bipartite_ftt_dual_top10_champion`)
- `check_submission.py --file submission.csv`: **Validation OK** (299,984 rows, valid IDs, strictly monotonic)
- `check_submission.py --file submissions/submission_loop_v37_public_top10.csv`: **Validation OK**
- `check_submission.py --file submissions/submission_loop_v37_private_top10.csv`: **Validation OK**
- `check_secrets.py`: **secrets scan OK** (zero exposed credentials or tokens)
- `git status`: **Clean working tree** (on `main` at `6c85b23`)
