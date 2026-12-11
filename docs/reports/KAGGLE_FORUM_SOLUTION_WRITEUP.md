# Playground Series s6e11 — Competition Writeup

## Overview
This repository implements a multi-paradigm tabular machine learning pipeline for **Kaggle Playground Series s6e11**. It combines diverse gradient boosted decision trees, deep tabular architectures, and rank-calibrated ensembling under strict leak-free cross-validation.

## System Architecture (`src/`)
- **Fold & Feature Engineering (`make_folds.py`, `features.py`, `features_v59.py`):**
  Generates stratified cross-validation splits and leak-free out-of-fold feature transformations.
- **Multi-Paradigm Model Zoo (`train_sota_pipeline.py`, `train_ft_transformer_residual.py`, `train_tabnet_sparse_mask_10fold.py`, `train_plr_neural_net_10fold.py`, `train_catboost_rea_oblivious_10fold.py`, `train_v63_private_fortress_models.py`):**
  Trains diverse model families across 10-fold CV: LightGBM, XGBoost, CatBoost, FT-Transformer, TabNet, PLR Neural Networks, and Bipartite GLMs.
- **Ensembling & Post-Processing (`opt_rank_weights.py`, `apex_super_consensus.py`, `blend_v73_monya_loop.py`, `uid_postprocess_v59_clean.py`):**
  Optimizes rank-weighted blends and applies leak-free post-processing to maximize generalization across both public and private splits.

## What Worked vs. What Didn't Work
### What Worked
- **Multi-Paradigm Diversity:** Blending GBDTs with neural tabular architectures (FT-Transformer, PLR-NN, TabNet) consistently outperformed single-family ensembles.
- **Rank-Based Blending (`opt_rank_weights.py`):** Stabilized ensemble weights across folds and reduced variance on unseen test splits.

### What Didn't Work
- **Aggressive Post-Processing on Small Subgroups:** Over-tuned group adjustments hurt out-of-fold stability and were replaced by `uid_postprocess_v59_clean.py`.

## Hardware & Reproducibility
- **Environment:** Python 3.12+, `uv` package manager, GPU (for neural tabular models) / multi-core CPU (for GBDTs).
- **Data:** Download competition data via `kaggle competitions download -c playground-series-s6e11` into `data/` (gitignored).
- **Verification:** Run `bash run.sh` or `make all`.
