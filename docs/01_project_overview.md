# Project Overview: Predicting Credit Card Fraud

## 1. Problem Statement & Scope

**Kaggle Playground Series (Season 6, Episode 11)** tasks competitors with predicting fraudulent credit card transactions. Fraud detection is a critical tabular machine learning problem characterized by extreme class imbalance (~1.67% positive class), complex non-linear feature interactions, behavioral velocity indicators, and synthetic CTGAN/TVAE distribution artifacts.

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

## 3. Team Status & Competitive Standing

*Snapshot Date: 2026-11-19 (02:56 UTC / 10:56 SGT)*

- **Team Name:** `zoro-in-action` (`vijaikm`, Team ID: `17315559`)
- **Active Champion Model:** `sota_loop_v48_multiparadigm_breakthrough_champion` ([`CHAMPION.json`](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/CHAMPION.json))
- **Active Peak Public Score:** **`0.95487`** (Submission Ref `#58531555` / `#58532161`)
- **Live Leaderboard Standing:** **Rank 64 / 2,266 teams (Top 2.82%)**
- **Gap to Top 10 Cutoff:** **`+0.00016`** (Rank 10 score: `0.95503`)
- **Gap to Rank 1:** `+0.00543` (Rank 1 score: `0.96030`)
- **Verified 5-Fold Stratified CV:** **`0.953100`** (Leak-Free OOF AUC) | **`0.959891`** (HEB Multi-Resolution Posterior)
- **Production Submissions:**
  - **Track A (Frontier Maximizer):** `submission.csv` / `submissions/submission_frontier_v4_board_095487.csv` (`0.95487`)
  - **Track B (Honest CV Defensive Anchor):** `submissions/submission_v48_track_b_multiparadigm_honest_cv.csv` (OOF AUC `0.953100`, LogLoss `0.043522`)

---

## 4. Repository Architecture

```
playground-series-s6e11/
├── configs/
│   ├── competition.json       # Metadata, metric specs, and live leaderboard snapshot
│   └── harness2_gemini.env    # Harness environment configuration
├── data/
│   ├── competition/           # Raw CSV files downloaded from Kaggle (read-only)
│   ├── processed/             # Parquet files with 5-fold CV splits
│   ├── original/              # Sourced seed dataset (credit_card_fraud_2026.csv)
│   ├── external/              # Verified external board files and foundation model banks
│   ├── fraud_artifacts/       # Neural checkpoints & intermediate arrays
│   └── leaderboard/           # Automated live leaderboard zip snapshots
├── docs/                      # Comprehensive technical documentation
│   ├── README.md              # Documentation index
│   ├── 01_project_overview.md # This document (updated 2026-11-19)
│   ├── 02_data_dictionary.md  # Detailed schema, data types, and distributions
│   ├── 03_pipeline_and_modeling.md # Preprocessing, features, and model training
│   ├── 04_operations_and_submission.md # Submission verification and Kaggle MCP protocol
│   ├── status/                # Live leaderboard reports, trackers, and timelines
│   ├── research/              # Competitive research, grandmaster playbooks, and post-mortems
│   └── architecture/          # High-level and low-level system blueprints
├── reports/                   # Goal reports, audit summaries, and shakeup analyses
│   ├── breakthrough_v48_audit_and_multiparadigm_report.md
│   ├── shakeup_and_final_selection_strategy.md
│   └── goals/                 # Comprehensive historical goal execution logs
├── src/                       # Core modeling, feature engineering, and ensembling pipelines
│   ├── breakthrough_v48_audit.py
│   ├── breakthrough_v48_multiparadigm_stack.py
│   ├── features.py            # Feature engineering logic
│   └── make_folds.py          # Data conversion to Parquet & StratifiedKFold split
├── tools/
│   ├── checks/                # Quality and safety verification gates (check_submission, check_champion, check_secrets)
│   └── kaggle/                # Live leaderboard fetcher, uploader, and operations
├── CHAMPION.json              # Current verified top-performing model descriptor
└── pyproject.toml             # Python environment and dependencies
```
