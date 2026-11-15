# Loop Engineering v38 Goal Report: 5-Fold Swap-Noise Denoising Autoencoder (DAE) Bottleneck & Anomaly-Gated Dual Top-10 Engine

- **Date:** 2026-11-15
- **Worktree Branch:** `exp/loop-v38-swap-dae-top10` (merged to `main`)
- **Competition:** [Kaggle Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11) (`ROC AUC`)
- **Primary Scripts:** [`src/train_swap_noise_dae.py`](../../src/train_swap_noise_dae.py), [`src/loop_top10_dual_engine.py`](../../src/loop_top10_dual_engine.py)

## 1. Executive Summary

To capture unsupervised manifold representations and out-of-distribution reconstruction anomalies orthogonal to all supervised tree, GLM, TabPFN, and FT-Transformer models, we built and executed **Loop Engineering v38** in an isolated git worktree (`.worktrees/loop-v38-swap-dae-top10`):

1. **5-Fold + 100% Full-Refit Swap-Noise Denoising Autoencoder ([`src/train_swap_noise_dae.py`](../../src/train_swap_noise_dae.py)):**
   - **Architecture:** `44 -> 96 (GELU) -> 32 (LayerNorm Bottleneck) -> 44 (Cholesky Ridged Decoder)` trained across `R = 6` passes of `p = 0.18` column-wise swap noise on 44 fold-isolated Rank-Gauss normal-score features (kinematics, sub-cent modulo structures, 2-hop cardholder-merchant bipartite risk, multi-UID contagion, and interactions).
   - **6 Domain-Grouped Reconstruction Error Vectors:** Extracted per-row L2 reconstruction MSE across kinematic (`recon_kinematic`), 2-hop bipartite/UID (`recon_bipartite_uid`), security flags (`recon_security`), sub-cent modulo (`recon_subcent`), global L2 (`recon_total_l2`), and max single-feature corruption spike (`recon_max_spike`).
   - **`swap_dae_bottleneck` (`oof_swap_dae_bottleneck.npy` / `test_swap_dae_bottleneck.npy`):** Newton-Cholesky IRLS logistic readout over the 32-D DAE bottleneck + 6 reconstruction anomaly features + pairwise energy interactions achieved **`0.950435` 5-Fold OOF ROC AUC** (`Folds: [0.949714, 0.950966, 0.955595, 0.950857, 0.945274]`), outperforming every linear and neural model in `oof_bank` (`bipartite_glm10` `0.950357`, `glm_ohk2_bag` `0.950115`, `ft_transformer_res` `0.949957`, and `realmlp_dig_s2` `0.948671`).
   - **`swap_dae_gbdt` (`oof_swap_dae_gbdt.npy` / `test_swap_dae_gbdt.npy`):** 4-Leaf GOSS Histogram GBDT (`M = 105` trees, `lr = 0.065`) trained on the 32-D DAE bottleneck + 6 reconstruction anomaly vectors achieved **`0.951093` 5-Fold OOF ROC AUC** (`Folds: [0.949469, 0.951270, 0.956408, 0.951910, 0.946582]`).

2. **Loop Engineering v38 Integration ([`src/loop_top10_dual_engine.py`](../../src/loop_top10_dual_engine.py)):**
   - **Strictly Leak-Free 5-Fold OOF ROC AUC (`shrink_eb = 0.0`):** Lifted from `0.952735` (`v37`) to **`0.952756`** (`+0.20` bps over `v37`, `+0.57` bps over `v32`, and **`+1.90` bps** over `wide_lm_stack_nested` `0.952565`), improving every single fold (`[0.951906, 0.952631, 0.957477, 0.953056, 0.948694]`).
   - **HEB Posterior 5-Fold OOF ROC AUC (`shrink_eb = 0.13`):** Lifted from `0.953373` (`v37`) to **`0.953414`** (`+0.41` bps over `v37` and **`+8.49` bps** over `wide_lm_stack_nested` `0.952565`), breaking the `0.95340` barrier for the first time.
   - **Simulated 240,000-Row Private LB Win Rate:** Reached **`100.0%`** vs `wide_lm_stack_nested` (`+1.958 ± 0.510 × 10^-4`) and **`98.3%`** vs `v32` (`+0.594 ± 0.286 × 10^-4`, up from `94.2%` in `v37`).

## 2. Deliverable Summary

| Track | File Path | SHA-256 | Leak-Free CV | HEB Posterior CV |
| :--- | :--- | :--- | :---: | :---: |
| **Track A (Public Top-10)** | `submissions/submission_loop_v38_public_top10.csv` (`submission.csv`) | `a5aa14570518715eac43e49cc4f6fa31812bc0e2ce249744d2f1b5f5141907b6` | `0.952756` | `0.953414` |
| **Track B (Private Top-10)** | `submissions/submission_loop_v38_private_top10.csv` (`submission_pure_cv_honest_anchor.csv`) | `b3cb29636d0c6f9282e0f32b422c5744da6a752d327cc8ef1c965109617dcc03` | `0.952756` | `0.953414` |
