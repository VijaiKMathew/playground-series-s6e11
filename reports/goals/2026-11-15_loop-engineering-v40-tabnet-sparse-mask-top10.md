# Goal Execution Report: Loop Engineering v40 — 10-Fold TabNet Sparse Feature-Masking Architecture (`Leak-Free CV 0.952810` | `HEB CV 0.953456`)

**Competition:** [Kaggle Playground Series Season 6 Episode 11 (`playground-series-s6e11` — Predicting Credit Card Fraud)](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Execution Timestamp:** 2026-11-15T22:25:00+05:30  
**Worktree & Branch:** `.worktrees/loop-v40-tabnet` (`exp/loop-v40-tabnet` merged into `main`)  
**Engine Module:** [`src/loop_top10_dual_engine.py`](../../src/loop_top10_dual_engine.py)  
**Trainer Module:** [`src/train_tabnet_sparse_mask_10fold.py`](../../src/train_tabnet_sparse_mask_10fold.py)  
**Master Markdown Guide:** [`TOP10_PUBLIC_AND_PRIVATE_LOOP_ENGINEERING_GUIDE.md`](../../TOP10_PUBLIC_AND_PRIVATE_LOOP_ENGINEERING_GUIDE.md)  

## Summary of Achievements

1. **Implemented and Trained 10-Fold TabNet Sparse Feature-Masking Network (`src/train_tabnet_sparse_mask_10fold.py`):**
   - Implemented Arik & Pfister (Google Cloud AI, AAAI 2021) TabNet: Attentive Interpretable Tabular Learning with sequential multi-step attention and sparse feature selection.
   - 3 decision steps with Sparsemax Attentive Transformers computing sparse instance-wise masks $M[t] \in [0, 1]^D$, prior scale updates $P[t] = \prod (\gamma - M[i])$, and multi-layer Gated Linear Units (GLU) with Ghost Batch Normalization.
   - **Model 1 (`tabnet_sparse10`):** 10-Fold OOF ROC AUC = **`0.950125`** ([0.952724, 0.946495, 0.950673, 0.951095, 0.954492, 0.957100, 0.945390, 0.955917, 0.942370, 0.947894]).
   - **Model 2 (`tabnet_sparse_gbdt10`):** 10-Fold OOF ROC AUC = **`0.950592`** ([0.952862, 0.947059, 0.950906, 0.951339, 0.954606, 0.957108, 0.945762, 0.956072, 0.943426, 0.947871]).
   - Extracted 4-column sparse mask statistics: `tabnet_mask_sparsity`, `tabnet_mask_divergence`, `tabnet_kinematic_share`, and `tabnet_uid_share`.

2. **Loop Engineering v40 Multi-Agent Progression:**
   - Integrated TabNet sparse feature selection alongside 10-Fold Contrastive GAT, 5-Fold Swap-Noise DAE, Option 1 Bipartite Trees, and Option 3 FT-Transformer.
   - **Strictly Leak-Free 5-Fold OOF ROC AUC (`shrink_eb = 0.0`):** **`0.952810`** (`+0.000028` vs `v39`, `+0.000054` vs `v38`, `+0.000245` vs `wide_lm_stack_nested`).
   - **HEB Posterior 5-Fold OOF ROC AUC (`shrink_eb = 0.13`):** **`0.953456`** (`+0.000024` vs `v39`, `+0.000042` vs `v38`, `+0.000891` vs `wide_lm_stack_nested`).
   - **Per-Fold Leak-Free AUCs:** `[0.951977, 0.952649, 0.957499, 0.953130, 0.948763]`.
   - **Private LB (240k) Simulated Win Rate:** **`100.0%` vs `wide_lm_stack_nested`** and **`100.0%` vs `v32`**.

3. **Dual Top-10 Deliverables:**
   - **Track A (Public LB Top-10 Maximizer):** `submissions/submission_loop_v40_public_top10.csv` & `submission.csv` (`sha256: d569bcef1ba158888b84d10ae20ad0d8f9f19fd9f934714cdcb745492def38e5`).
   - **Track B (Private LB Top-10 Shakeup-Proof Champion):** `submissions/submission_loop_v40_private_top10.csv` & `submissions/submission_pure_cv_honest_anchor.csv` (`sha256: 9358692f45922ba3bf426538b1006d87ba2a2d1689d490f095f3b5616aaf8f67`).
