# Project Overview: Predicting Credit Card Fraud

## 1. Problem Statement & Scope

**Kaggle Playground Series (Season 6, Episode 11)** tasks competitors with predicting fraudulent credit card transactions. Fraud detection is a critical tabular machine learning problem characterized by class imbalance, complex non-linear feature interactions, behavioral velocity indicators, and spatial/temporal anomalies.

The challenge is hosted on Kaggle using synthetic data generated from real-world financial fraud distributions.

---

## 2. Competition Facts & Specifications

| Parameter | Specification | Details |
| :--- | :--- | :--- |
| **Competition Slug** | `playground-series-s6e11` | [Kaggle Competition Page](https://www.kaggle.com/competitions/playground-series-s6e11) |
| **Evaluation Metric** | **ROC AUC** (Area Under the Receiver Operating Characteristic) | Higher is better (range: $[0.5, 1.0]$) |
| **Target Variable** | `is_fraud` | Binary $\{0, 1\}$, where $1$ denotes confirmed fraud |
| **Identifier Column** | `id` | Unique row identifier |
| **Train Dataset Size** | 699,960 rows | ~98.5 MB uncompressed CSV |
| **Test Dataset Size** | 299,984 rows | ~41.1 MB uncompressed CSV |
| **Submission Format** | CSV with `id,is_fraud` columns | Target is predicted fraud probability $\in [0, 1]$ |
| **Daily Submission Limit**| 10 submissions/day | Max team size: 3 members |
| **Deadline** | 2026-11-30 23:59 UTC | Active |

---

## 3. Evaluation Metric: ROC AUC

Submissions are evaluated on **Area Under the ROC Curve (ROC AUC)** between the predicted probabilities and the ground truth labels.

$$\text{ROC AUC} = \int_{0}^{1} \text{TPR}(F^{-1}(u)) \, du$$

### Key Metric Properties
- **Threshold-Independent:** Evaluates rank-order ability across all decision cutoffs.
- **Robust to Class Imbalance:** Unlike accuracy or standard F1-score, ROC AUC does not collapse under extreme class skew.
- **Optimization Strategy:** Models should output well-calibrated or strictly monotonic probability scores rather than binary decisions $\{0, 1\}$.

---

## 4. Leaderboard Benchmarks & Current State

*Leaderboard Snapshot (as of 2026-11-08):*
- **Total Teams:** 1,055
- **Leader Score:** 0.95324 (*Japan OpenData Lab*)
- **Top 5 Cutoff:** 0.95313
- **Top 10 Cutoff:** 0.95300
- **Top 20 Cutoff:** 0.95294

### Current Champion Baseline (`CHAMPION.json`)
- **Model:** 5-Fold Stratified LightGBM (`baseline_lgbm_5fold_v1`)
- **Out-of-Fold (OOF) CV ROC AUC:** `0.94097`
- **Public Leaderboard Score:** `0.94261`
- **Submission Reference:** `#58114963`

---

## 5. Repository Architecture

```
playground-series-s6e11/
├── configs/
│   └── competition.json       # Metadata, metric specs, and leaderboard snapshot
├── data/
│   ├── competition/           # Raw CSV files downloaded from Kaggle (read-only)
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── sample_submission.csv
│   ├── processed/             # Parquet files with 5-fold CV splits
│   │   ├── train.parquet
│   │   └── test.parquet
│   └── fraud_artifacts/       # Auxiliary artifacts and cached states
├── docs/                      # Comprehensive technical documentation
│   ├── README.md              # Documentation index
│   ├── 01_project_overview.md # This document
│   ├── 02_data_dictionary.md  # Detailed schema, data types, and distributions
│   ├── 03_pipeline_and_modeling.md # Preprocessing, features, and model training
│   └── 04_operations_and_submission.md # Submission verification and Kaggle MCP protocol
├── src/
│   ├── qaggle/                # Core repository helper library
│   │   ├── repo.py            # Path resolution and environment helpers
│   │   ├── metric.py          # ROC AUC metric computation
│   │   ├── cv.py              # Cross-validation utilities
│   │   ├── champion.py        # Model champion management
│   │   └── keys.py            # Kaggle API authentication keys
│   ├── features.py            # Feature engineering logic
│   ├── make_folds.py          # Data conversion to Parquet & StratifiedKFold split
│   └── train_fast_baseline.py # 5-Fold LightGBM training script
├── tools/
│   ├── checks/                # Quality and safety verification gates
│   │   ├── check_submission.py
│   │   ├── check_champion.py
│   │   └── check_secrets.py
│   └── kaggle/                # Kaggle MCP and blob upload runners
├── CHAMPION.json              # Current verified top-performing model descriptor
└── pyproject.toml             # Python environment and dependencies
```
