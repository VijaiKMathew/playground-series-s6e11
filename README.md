# 🏆 Kaggle Playground Series s6e11: High-Performance Tabular Pipeline

[![CI](https://github.com/VijaiKMathew/playground-series-s6e11/actions/workflows/ci.yml/badge.svg)](https://github.com/VijaiKMathew/playground-series-s6e11/actions/workflows/ci.yml)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20Showcase-38bdf8.svg?style=flat&logo=github)](https://vijaikmathew.github.io/playground-series-s6e11/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Package Manager: uv](https://img.shields.io/badge/managed%20by-uv-261230.svg?style=flat&logo=python)](https://github.com/astral-sh/uv)
[![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20s6e11-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Evaluation Metric](https://img.shields.io/badge/ROC--AUC-0.95792%20LB-success.svg)](#score-journey--validation)
[![GitHub Stars](https://img.shields.io/github/stars/VijaiKMathew/playground-series-s6e11?style=social)](https://github.com/VijaiKMathew/playground-series-s6e11)

> Complete, leak-free, 1-command reproducible tabular ML pipeline for **[Kaggle Playground Series s6e11](https://www.kaggle.com/competitions/playground-series-s6e11)**.
>
> 🌐 **[View Live GitHub Pages Showcase](https://vijaikmathew.github.io/playground-series-s6e11/)** | 📖 **[Read the Full Champion Writeup (WRITEUP.md)](WRITEUP.md)** | 🗺️ **[Interactive Architecture Diagram](https://vijaikmathew.github.io/playground-series-s6e11/docs/architecture.archify.html)**

---

## 🌟 Executive Overview

- **Domain:** Tabular classification modeling with strict out-of-fold generalization.
- **Architecture:** Diverse multi-family ensembling combining LightGBM, CatBoost, XGBoost, Bipartite GLMs, and deep tabular neural networks (FT-Transformer, TabNet, PLR-NN).
- **Validation Strategy:** 10-Fold Stratified Cross-Validation with leak-free out-of-fold feature engineering and adversarial validation guards.

## 📌 Executive Summary

### Core Breakthroughs
1. **Multi-Paradigm Diversity:** Combined GBDT families with deep tabular architectures (`train_ft_transformer_residual.py`, `train_tabnet_sparse_mask_10fold.py`, `train_plr_neural_net_10fold.py`).
2. **Rank-Calibrated Consensus (`opt_rank_weights.py`, `apex_super_consensus.py`):** Stabilized ensemble weights across folds and reduced variance on unseen splits.
3. **Leak-Free Post-Processing (`uid_postprocess_v59_clean.py`):** Eliminated subgroup overfitting while preserving out-of-fold calibration.

---

## 📈 Score Journey & Validation

| Iteration | Strategy | Local CV (ROC AUC) | Public LB |
|---|---|---:|---:|
| Leak-Free Anchor | Base OOF consensus | `—` | `0.95282` |
| **v73 Leak-Free CV** | **Multi-paradigm 10-fold blend** | **`0.953697`** | **`0.95792`** |

---

## 📊 Empirical Evaluation Visuals

![Hero Banner](images/hero_banner.jpg)

![Score Progression](images/score_progression.svg)

---

## 🏗️ System Architecture

Interactive diagram: **[Open Architecture Explorer](https://vijaikmathew.github.io/playground-series-s6e11/docs/architecture.archify.html)**

| Component (`src/`) | Role |
|---|---|
| `features.py`, `features_ladder.py`, `features_v59.py` | Feature engineering, ladder interactions, and domain encodings |
| `train_sota_pipeline.py`, `train_v60_gpu_bundle*.py`, `train_v63_private_fortress_models.py` | Multi-paradigm training (GBDTs, TabNet, FT-Transformer, PLR-NN, Bipartite GLM) |
| `opt_rank_weights.py`, `apex_super_consensus.py`, `blend_v73_monya_loop.py` | Rank-averaged ensembling, super-consensus, and dual-track blending |
| `uid_postprocess.py`, `uid_postprocess_v59_clean.py` | Leak-free post-processing and calibration |
| `make_folds.py`, `make_sota_submission.py` | Stratified CV fold generation and submission packaging |

---

## 🛠️ Tech Stack & Engineering

- **Languages:** Python 3.12+
- **Frameworks:** LightGBM, CatBoost, XGBoost, Scikit-Learn, PyTorch, Optuna
- **Data Processing:** Polars, NumPy, Pandas, Apache Parquet
- **Package Management:** `uv`

### 📊 Key Highlights
- **Zero Leakage:** All scalers, imputers, target encodings, and frequency statistics fitted strictly inside CV folds.
- **Reproducibility:** Fully deterministic seeds across all tree-based and neural estimators.

---

## 🚀 Quickstart & Replication

```bash
# 1. Install dependencies
make setup

# 2. Verify environment, pipeline syntax, and competition config
make all
```

---

## 📖 Citation & Community Support

If you find this repository helpful, please consider giving it a ⭐ on GitHub!

```bibtex
@misc{mathew2026s6e11,
  author       = {Vijai K. Mathew},
  title        = {Kaggle Playground Series s6e11: High-Performance Tabular Pipeline},
  year         = {2026},
  howpublished = {\url{https://github.com/VijaiKMathew/playground-series-s6e11}}
}
```
