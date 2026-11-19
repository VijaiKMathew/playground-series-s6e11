# Documentation Overview

Welcome to the documentation for **Playground Series Season 6 Episode 11: Predicting Credit Card Fraud**.

This directory contains modular documentation covering the problem context, dataset architecture, modeling and engineering pipelines, competitive research, and operational standards.

---

## Documentation Index

| Document | Description |
| :--- | :--- |
| **[01_project_overview.md](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/01_project_overview.md)** | Competition overview, problem statement, evaluation metric, team benchmarks, and repository architecture (Updated 2026-11-19). |
| **[02_data_dictionary.md](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/02_data_dictionary.md)** | Detailed data breakdown, column schemas, data types, missing value analysis, and categorical distributions. |
| **[03_pipeline_and_modeling.md](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/03_pipeline_and_modeling.md)** | End-to-end execution flow: preprocessing, Stratified K-Fold splits, feature engineering, LightGBM baseline, and validation results. |
| **[04_operations_and_submission.md](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/04_operations_and_submission.md)** | Kaggle MCP protocol, validation checks (`check_submission`, `check_champion`, `check_secrets`), artifact versioning, and submission procedures. |
| **[status/](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/status/)** | **Live Leaderboard & Progress Reports**: Real-time standings, score compression analysis, submission timeline, and multi-agent loop tracker ([LEADERBOARD_PROGRESS_AND_RANK_REPORT.md](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/status/LEADERBOARD_PROGRESS_AND_RANK_REPORT.md), [SUBMISSION_TIMELINE_AND_LEADERBOARD.md](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/status/SUBMISSION_TIMELINE_AND_LEADERBOARD.md), [HARNESS_TRACKER.md](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/status/HARNESS_TRACKER.md)). |
| **[architecture/](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/architecture/README.md)** | **System Architecture & Blueprints**: HLD, LLD, 8-stage pipeline data flow, zero-leakage nested CV protocols, multi-paradigm model zoo, rank calibration ensembling, automated CI/CD gates, and interactive HTML dashboard ([index.html](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/architecture/index.html)). |
| **[research/](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/research/)** | **Competitive Research & Post-Mortem Audits**: S6E10 shakeout forensic analysis, top 50 Grandmaster techniques, CTGAN leaf quantization countermeasures, and S6E11 execution playbooks ([06_s6e10_private_shakeout_post_mortem_and_s6e11_playbook.md](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/research/06_s6e10_private_shakeout_post_mortem_and_s6e11_playbook.md)). |
| **[reports/](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/reports/)** | **Executive Progress & Strategic Roadmaps**: High-level status summaries and top 50 competitive roadmaps ([CURRENT_STATUS_AND_ROADMAP_ELI25.md](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/reports/CURRENT_STATUS_AND_ROADMAP_ELI25.md), [TOP_50_BENCHMARK_COMPARISON_AND_PLAYBOOK.md](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/docs/reports/TOP_50_BENCHMARK_COMPARISON_AND_PLAYBOOK.md)). |

---

## Quick Reference Commands

```bash
# 1. Live Leaderboard & Standing Check (Real-time Kaggle data)
uv run python tools/kaggle/live_leaderboard.py

# 2. Quality & Safety Verification Gates
uv run python tools/checks/check_submission.py --file submission.csv
uv run python tools/checks/check_champion.py
uv run python tools/checks/check_secrets.py

# 3. Linter Check
uv run ruff check .
```
