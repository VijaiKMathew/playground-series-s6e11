# Goal Execution Report: Loop Engineering v37 — Option 1 (10-Fold Bipartite GLM-Boost GBDT) & Option 3 (5-Fold FT-Transformer Residual) Integration (`Leak-Free CV 0.952735` | `Private Win Rate 94.2%`)

**Competition:** [Kaggle Playground Series Season 6 Episode 11 (`playground-series-s6e11` — Predicting Credit Card Fraud)](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Execution Timestamp:** 2026-11-15T17:04:00+05:30  
**Worktree & Branch:** `.worktrees/loop-v37-bipartite-ftt-top10` (`exp/loop-v37-bipartite-ftt-top10` merged into `main`)  
**Engine Modules:**
- [`src/train_bipartite_glm_boost_10fold.py`](../../src/train_bipartite_glm_boost_10fold.py) (Option 1)
- [`src/train_ft_transformer_residual.py`](../../src/train_ft_transformer_residual.py) (Option 3)
- [`src/loop_top10_dual_engine.py`](../../src/loop_top10_dual_engine.py) (Loop v37 Dual-Track Engine)

## Summary of Achievements

1. **Option 1 — Trained 10-Fold Full-Refit Bipartite GLM-Boost GBDT & Oblivious Trees (`src/train_bipartite_glm_boost_10fold.py`):**
   - Injected the 8 unsupervised 2-Hop Bipartite Cardholder-Merchant Diffusion and Multi-UID Contagion features directly into Level-1 10-fold + 100% full-refit model training:
     - `bipartite_gb_obliv10` (10-Fold + Full-Refit Depth-3 Symmetric/Oblivious Newton Tree Booster): **`0.951600` OOF ROC AUC** (surpassing `gb_bag5` `0.951506`, `gb_bag10` `0.951496`, and `gbc_bag3` `0.951258` in `oof_bank`).
     - `bipartite_glm10` (10-Fold + Full-Refit float64 Newton-Cholesky IRLS GLM): **`0.950357` OOF ROC AUC**.
     - `bipartite_gb_tree10` (10-Fold + Full-Refit 4-Leaf GOSS Newton Histogram GBDT): **`0.949108` OOF ROC AUC**.
2. **Option 3 — Trained 5-Fold Full-Refit Feature-Tokenizer Self-Attention Residual Network (`src/train_ft_transformer_residual.py`):**
   - Trained a 2-seed-per-fold + 100% full-refit `FT-Transformer Residual` model (`d_model=44`) with Quantile-Normal numerical inputs, Multi-Head Feature Self-Attention, GELU FFN, and exact `float64` Newton-Cholesky readout calibration on top of the GLM margin:
     - `ft_transformer_res`: **`0.949957` 5-Fold OOF ROC AUC** (beating every `RealMLP` in `oof_bank` by `+12.86` bps and `tabpfn_100k` by `+11.24` bps).
3. **Loop Engineering v37 Integration (`src/loop_top10_dual_engine.py`):**
   - **Strictly Leak-Free 5-Fold OOF ROC AUC (`shrink_eb = 0.0`):** **`0.952735`** (`+0.000006` vs `v36`, `+0.000013` vs `v35`, `+0.000036` vs `v32`, `+0.000170` vs `wide_lm_stack_nested`).
   - **Simulated 240k Private LB Win Rate:** **`100.0%` vs `wide_lm_stack_nested`** (`+1.761 ± 0.496 × 10^-4`) and **`94.2%` vs `v32`** (`+0.397 ± 0.227 × 10^-4`, up from `88.0%` in `v35` and `91.0%` in `v36`).
   - **Track A (Public LB Top-10 Maximizer):** `submissions/submission_loop_v37_public_top10.csv` & `submission.csv` (`sha256: 9b6760b144262a81fd91a0169b1a06b257dc065f7d938b77b6c19a4d2bb93cd1`)
   - **Track B (Private LB Top-10 Shakeup-Proof Champion):** `submissions/submission_loop_v37_private_top10.csv` & `submissions/submission_pure_cv_honest_anchor.csv` (`sha256: 9966fbb4cb1b687492396af9c5271a03e6895f8aa0642106a0260123d9faecc2`)
