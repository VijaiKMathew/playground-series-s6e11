# Documentation Overview

Welcome to the documentation for **Playground Series Season 6 Episode 11: Predicting Credit Card Fraud**.

This directory contains modular documentation covering the problem context, dataset architecture, modeling and engineering pipelines, and operational standards.

---

## Documentation Index

| Document | Description |
| :--- | :--- |
| **[01_project_overview.md](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/playground-series-s6e11/docs/01_project_overview.md)** | Competition overview, problem statement, evaluation metric, team benchmarks, and repository architecture. |
| **[02_data_dictionary.md](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/playground-series-s6e11/docs/02_data_dictionary.md)** | Detailed data breakdown, column schemas, data types, missing value analysis, and categorical distributions. |
| **[03_pipeline_and_modeling.md](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/playground-series-s6e11/docs/03_pipeline_and_modeling.md)** | End-to-end execution flow: preprocessing, Stratified K-Fold splits, feature engineering, LightGBM baseline, and validation results. |
| **[04_operations_and_submission.md](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/playground-series-s6e11/docs/04_operations_and_submission.md)** | Kaggle MCP protocol, validation checks (`check_submission`, `check_champion`, `check_secrets`), artifact versioning, and submission procedures. |
| **[architecture/](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/playground-series-s6e11/docs/architecture/README.md)** | **System Architecture & Blueprints**: HLD, LLD, 8-stage pipeline data flow, zero-leakage nested CV protocols, multi-paradigm model zoo, rank calibration ensembling, automated CI/CD gates, and interactive HTML dashboard ([index.html](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/playground-series-s6e11/docs/architecture/index.html)). |
| **[research/](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/playground-series-s6e11/docs/research/)** | **Competitive Research & Post-Mortem Audits**: S6E10 shakeout forensic analysis, top 50 Grandmaster techniques, CTGAN leaf quantization countermeasures, and S6E11 execution playbooks ([06_s6e10_private_shakeout_post_mortem_and_s6e11_playbook.md](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/playground-series-s6e11/docs/research/06_s6e10_private_shakeout_post_mortem_and_s6e11_playbook.md)). |

---

## Quick Reference Commands

```bash
# 1. Preprocess raw data & create 5-fold stratified splits
.venv/bin/python src/make_folds.py

# 2. Train baseline LightGBM model and generate submission
.venv/bin/python src/train_fast_baseline.py

# 3. Pre-flight checks
.venv/bin/python tools/checks/check_submission.py --file submission.csv
.venv/bin/python tools/checks/check_champion.py
.venv/bin/python tools/checks/check_secrets.py
.venv/bin/ruff check .
```
