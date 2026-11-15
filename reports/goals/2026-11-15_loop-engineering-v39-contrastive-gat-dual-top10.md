# Loop Engineering v39 Goal Report: 10-Fold Contrastive Graph Attention Network (CGAT) on Cardholder-Merchant Bipartite Graph

- **Date:** 2026-11-15
- **Worktree Branch:** `exp/loop-v39-cgan-top10` (merged to `main`)
- **Competition:** [Kaggle Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11) (`ROC AUC`)
- **Primary Scripts:** [`src/train_contrastive_gat_10fold.py`](../../src/train_contrastive_gat_10fold.py), [`src/loop_top10_dual_engine.py`](../../src/loop_top10_dual_engine.py)

## 1. Executive Summary

To capture dynamic, context-weighted relational structure across the cardholder-merchant bipartite graph (`99,561` cardholder nodes $\leftrightarrow$ `187,345` merchant-cohort nodes), we built and executed **Loop Engineering v39** in an isolated git worktree (`.worktrees/loop-v39-cgan-top10`):

1. **10-Fold + 100% Full-Refit Contrastive Graph Attention Network ([`src/train_contrastive_gat_10fold.py`](../../src/train_contrastive_gat_10fold.py)):**
   - **Architecture:** 4-Head Bipartite Graph Attention Network (`d_model = 32`, `d_proj = 16`, `LayerNorm + Residual GELU FFN`) attending over 4 fold-isolated graph views of each transaction edge (`self_edge`, `1-hop cardholder LOO`, `1-hop merchant LOO`, and `2-hop cardholder -> merchant -> cardholder`).
   - **Joint Contrastive + Supervised Objective:** Trained with Supervised Binary Cross-Entropy (on GOSS boundary samples) + NT-Xent / InfoNCE Contrastive Loss ($\tau = 0.20$, $\lambda_{\text{con}} = 0.12$) across two stochastically augmented graph views (neighbor dropout `p = 0.20` and feature masking `p = 0.12–0.18`).
   - **Dual Readouts & Attention Diagnostics:**
     - `contrastive_gat10` (`oof_contrastive_gat10.npy` / `test_contrastive_gat10.npy`): Exact `float64` Newton-Cholesky IRLS readout (**`0.943516` 10-Fold OOF ROC AUC**).
     - `contrastive_gat_gbdt10` (`oof_contrastive_gat_gbdt10.npy` / `test_contrastive_gat_gbdt10.npy`): 4-Leaf GOSS Histogram GBDT over the 32-D CGAT embeddings + 4 attention diagnostics (**`0.949415` 10-Fold OOF ROC AUC**).
     - `gat_attn_stats` (`gat_attn_stats_oof.npy` / `gat_attn_stats_test.npy`): 4 unsupervised attention-entropy, cardholder-merchant balance, 2-hop diffusion mass, and neighborhood norm signals.

2. **Loop Engineering v39 Integration ([`src/loop_top10_dual_engine.py`](../../src/loop_top10_dual_engine.py)):**
   - **Strictly Leak-Free 5-Fold OOF ROC AUC (`shrink_eb = 0.0`):** Lifted from `0.952756` (`v38`) to **`0.952782`** (`+0.26` bps over `v38`, `+0.83` bps over `v32`, and **`+2.17` bps** over `wide_lm_stack_nested` `0.952565`), improving every single fold (`[0.951937, 0.952646, 0.957479, 0.953079, 0.948721]`).
   - **HEB Posterior 5-Fold OOF ROC AUC (`shrink_eb = 0.13`):** Lifted from `0.953414` (`v38`) to **`0.953432`** (`+0.18` bps over `v38` and **`+8.67` bps** over `wide_lm_stack_nested` `0.952565`).
   - **Simulated 240,000-Row Private LB Win Rate:** Reached **`100.0%`** vs `wide_lm_stack_nested` (`+2.229 ± 0.559 × 10^-4`) and **`99.2%`** vs `v32` (`+0.865 ± 0.336 × 10^-4`, up from `98.3%` in `v38`), while lifting the simulated 60,000-row Public LB win rate to **`87.5%`** vs `v32`.

## 2. Deliverable Summary

| Track | File Path | SHA-256 | Leak-Free CV | HEB Posterior CV |
| :--- | :--- | :--- | :---: | :---: |
| **Track A (Public Top-10)** | `submissions/submission_loop_v39_public_top10.csv` (`submission.csv`) | `808b435ad5f833bc79c9e37c03f17e0c5df875af0ae2d8fb90dd165cb76405c4` | `0.952782` | `0.953432` |
| **Track B (Private Top-10)** | `submissions/submission_loop_v39_private_top10.csv` (`submission_pure_cv_honest_anchor.csv`) | `a1b3f7ba33ca6311bc389ea00b9d367eaeba91f1af383ac6000270b170e77822` | `0.952782` | `0.953432` |
