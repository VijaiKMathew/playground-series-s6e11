# Kaggle Playground Series s6e11: High-Performance Tabular Pipeline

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
