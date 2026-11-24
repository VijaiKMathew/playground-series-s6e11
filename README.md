# Kaggle Playground Series s6e11: High-Performance Tabular Pipeline

## 🚀 Current Status & Top 10% Roadmap

> **Current Phase:** 🟢 Top 2% Push · v57 Dual-Track Champion Deployed  
> **Champion Score:** `0.95565 Public LB / 0.952929 CV (Expected Private: 0.9557)` vs Top 10 Target: `> 0.95620 ROC-AUC (Top 10 Threshold)`  
> 📊 **Detailed Status Report:** [`STATUS.md`](STATUS.md)  
> 🗺️ **Interactive Architecture & Roadmap Dashboard:** [**`TOP10_ROADMAP_AND_SHOWCASE.html`**](TOP10_ROADMAP_AND_SHOWCASE.html)


Top-tier reproducible solution pipeline for Kaggle Playground Series s6e11.

## 🌟 Executive Overview
* **Domain**: Tabular classification and regression modeling with strict out-of-fold generalization.
* **Architecture**: Diverse multi-family ensembling combining LightGBM, CatBoost, XGBoost, and deep tabular neural networks.
* **Validation Strategy**: 5-Fold Stratified Cross-Validation with adversarial validation guards ensuring zero transductive target leakage.
* **Ensembling**: SOTA dual-anchor ensembling (`v25`), frontier consensus (`v27`), and tri-LM consensus (`v29`).

## 🛠️ Tech Stack & Engineering
* **Languages**: Python 3.12+
* **Frameworks**: LightGBM, CatBoost, XGBoost, Scikit-Learn, PyTorch, Optuna
* **Data Processing**: Polars, NumPy, Pandas, Apache Parquet
* **Package Management**: `uv`

## 📊 Key Highlights
- **Zero Leakage**: All scalers, imputers, target encodings, and frequency statistics fitted strictly inside CV folds.
- **Reproducibility**: Fully deterministic seeds across all tree-based and neural estimators.
