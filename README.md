# Playground Series s6e11

[![CI](https://github.com/VijaiKMathew/playground-series-s6e11/actions/workflows/ci.yml/badge.svg)](https://github.com/VijaiKMathew/playground-series-s6e11/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Package Manager: uv](https://img.shields.io/badge/managed%20by-uv-261230.svg?style=flat&logo=python)](https://github.com/astral-sh/uv)
[![Evaluation Metric](https://img.shields.io/badge/ROC--AUC-0.95792%20LB-success.svg)](#key-metrics--highlights)
[![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20s6e11-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Architecture](https://img.shields.io/badge/Architecture-Interactive%20Diagram-7c3aed)](https://vijaikmathew.github.io/playground-series-s6e11/docs/architecture.archify.html)
[![GitHub Stars](https://img.shields.io/github/stars/VijaiKMathew/playground-series-s6e11?style=social)](https://github.com/VijaiKMathew/playground-series-s6e11)

High-performance tabular ML pipeline and multi-paradigm ensembling for **Kaggle Playground Series Season 6, Episode 11** (`playground-series-s6e11`).

- **Solution Writeup:** [`WRITEUP.md`](WRITEUP.md)
- **Interactive Architecture Diagram:** [View Live Diagram](https://vijaikmathew.github.io/playground-series-s6e11/docs/architecture.archify.html)
- **Interactive Showcase:** [View Live Showcase](https://vijaikmathew.github.io/playground-series-s6e11/)

## Key Metrics & Highlights

| Metric | Value | Scope |
|---|---:|---|
| **Evaluation Metric** | **ROC AUC** | Binary tabular classification |
| **Leak-Free 10-Fold CV** | **0.953697** | `v73_monya_loop_leakfree` |
| **Verified Public LB** | **0.95792** | Track A (`0.95282` leak-free public anchor) |
| **Model Diversity** | **6+ Families** | LightGBM, XGBoost, CatBoost, FT-Transformer, TabNet, PLR-NN, Bipartite GLM |

## Architecture Overview (`src/`)

| Component | Role |
|---|---|
| `features.py`, `features_ladder.py`, `features_v59.py` | Feature engineering, ladder interactions, and domain encodings |
| `train_sota_pipeline.py`, `train_v60_gpu_bundle*.py`, `train_v63_private_fortress_models.py` | Multi-paradigm training (GBDTs, TabNet, FT-Transformer, PLR-NN, Bipartite GLM) |
| `opt_rank_weights.py`, `apex_super_consensus.py`, `blend_v73_monya_loop.py` | Rank-averaged ensembling, super-consensus, and dual-track blending |
| `uid_postprocess.py`, `uid_postprocess_v59_clean.py` | Leak-free post-processing and calibration |
| `make_folds.py`, `make_sota_submission.py` | Stratified CV fold generation and submission packaging |

## Quickstart

```bash
# Install dependencies
make setup

# Verify environment, pipeline syntax, and competition config
make all
```

---

If you find this repository helpful, please consider giving it a ⭐ on GitHub!
