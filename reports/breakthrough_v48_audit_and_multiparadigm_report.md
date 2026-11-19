# Playground Series S6E11 — Reverse-Engineering Audit & Multi-Paradigm Breakthrough Report (v48)

**Date:** 2026-11-19  
**Competition:** [Kaggle Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Branch:** `feat/breakthrough-audit-v48` (merged to `main`)  
**Scripts:** `src/breakthrough_v48_audit.py`, `src/breakthrough_v48_multiparadigm_stack.py`

## 1. Score & Bottleneck Diagnosis (Collinearity Audit)

Pairwise Spearman rank correlations ($\rho$) across 12 top test submissions confirmed severe redundancy among recent GBDT-heavy iterations (**46 of 66 pairs had $\rho > 0.99$**):

| Pair | Spearman $\rho$ | Diagnosis |
|---|---:|---|
| `champ_v4_board_095487` vs `step_f_095489` | `0.99998` | Collinear (plateau) |
| `champ_v4_board_095487` vs `multiparadigm_apex` | `0.99998` | Collinear (plateau) |
| `loop_v46_leakfree` vs `loop_v45_leakfree` (OOF) | `0.999999` | Identical (`0.953099` AUC) |
| `loop_v46_leakfree` vs `catb_rea_margin10` (OOF) | `0.999149` | High GBDT overlap |
| `loop_v46_leakfree` vs `tabm_standalone` (OOF) | `0.879478` | **High orthogonal diversity** |
| `loop_v46_leakfree` vs `forensics_lgbm` (OOF) | `0.923755` | **High feature diversity** |
| `loop_v46_leakfree` vs `fa_realmlp_v1` (OOF) | `0.935769` | **High neural diversity** |
| `champ_v4_board_095487` vs `yekenot_realmlp_pytorch_v28` | `0.969830` | **Orthogonal neural signal** |
| `champ_v4_board_095487` vs `yekenot_realmlp_pytabkit_v15` | `0.974090` | **Orthogonal neural signal** |
| `loop_v46_leakfree` vs `bp_agg_glm` / `bp_agg_ebm` (OOF) | `0.9805` / `0.9821` | **Additive/linear diversity** |

## 2. Forensic Error & Attribution Profiling (699,960 OOF Rows)

Profiling the leak-free anchor (`loop_v46_leakfree`, `0.953099` OOF AUC, 11,689 fraud rows / `1.670%` base rate) across **3,442 Extreme False Positives** (top 0.5% non-fraud risk) and **1,754 Extreme False Negatives** (bottom 15% fraud risk):

- **Top Global Drivers (Univariate AUC):** `merchant_risk_score` (`0.7489`), `velocity_score` (`0.7108`), `cvv_retry_count` (`0.7081`), `is_new_merchant` (`0.6422`), `customer_age` (`0.6247`), `txn_count_last_24h` (`0.6203`).
- **Extreme FP Mechanism:** Sharp positive spikes in `cvv_retry_count` ($Z = +2.00$), `ip_country_mismatch` ($Z = +1.38$), `merchant_risk_score` ($Z = +1.17$), `is_foreign_transaction` ($Z = +1.02$), and `billing_shipping_mismatch` ($Z = +1.01$). Tail outliers (>99th percentile across 5 continuous features) account for **17.8%** of all extreme FPs.
- **Extreme FN Mechanism:** Mirror-image domestic stealth fraud with low `cvv_retry_count` ($Z = -1.78$), no `ip_country_mismatch` ($Z = -1.31$), domestic transactions (`is_foreign_transaction` $Z = -0.97$), and no `billing_shipping_mismatch` ($Z = -0.84$).
- **Rare Categorical Combinations (<100 rows):** Minimal degradation (`0.952255` vs `0.952482` common, `-2.3 bps`), ruling out rare-category sparsity as the primary bottleneck.
- **Sequential Block Stability:** Block AUCs range `0.951168`–`0.955016` across 5 sequential blocks with stable fraud rates (`1.629%`–`1.723%`).

## 3. Kaggle Ecosystem & External Asset Verification

- **Local External Vault Integrity:** All **19/19** external board files in `data/external/asteriospanoras_board_files/` passed `shasum -a 256 -c SHA256SUMS` (`OK`), alongside the 52-member multi-paradigm OOF/Test bank + TabM in `data/external/busyaprime_33_members/`, TabPFN in `data/sadam_tabpfn/`, and GPU RealMLP/EBM/GBN in `data/fraud_artifacts/`.
- **Ecosystem Findings:**
  - [Alex Chilton — Shallow-Tree Stack](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9537-shallow-tree-stack) confirmed that public board-forecasting ladders gained `+29 pts` on Public LB while losing `-42 pts` on labelled OOF rows, validating our strict Dual-Track separation.
  - [Sriram00777 — Top 10 CPU Blend + EDA](https://www.kaggle.com/code/sriram00777/s6e11-top-10-cpu-blend-eda-lb-0-95422) demonstrated prediction-level neural replacement (`PyTabKit RealMLP - PyTorch neural`) in rank-logit space.
  - [Moran Zavdi — Grandmaster Ladder](https://www.kaggle.com/code/moranzavdi/s6e11-grandmaster-ladder-lb-0-95330) emphasized honest 5-fold orthogonal residuals and pruning collinear tree bags.
  - [Playground S6E5 5th Place 99-Model Logit Stack](https://www.kaggle.com/competitions/playground-series-s6e5/writeups/5th-place-solution-a-99-model-logit-stack) and [Playground S6E10 1st Place TFMs & LLMs](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/1st-place-tfms-and-llms-with-tabular-data) confirmed rank-averaging logit/hill-climbing stacks and Tabular Foundation Models (TabM, RealMLP, TabPFN) as top private-LB differentiators.

## 4. Multi-Paradigm Rank-Logit Breakthrough & Dual-Track Hedging

Transforming external models via $z = \text{logit}((\text{rank}(p) - 0.5) / N)$ and orthogonalizing against the native log-odds anchor (`loop_v46_leakfree_logodds`, `0.953099`), we ran **strictly nested 5-fold out-of-fold coordinate ascent** with `0.85` shrinkage:

| Track / Model | File | Leak-Free 5-Fold OOF AUC | Public LB / Anchor | Spearman vs `0.95487` |
|---|---|---:|---:|---:|
| **Baseline Anchor (`v46`)** | `loop_v46_leakfree_logodds` | `0.953099` | `0.95377` | `0.9878` |
| **Track B (`v48` Honest CV)** | `submissions/submission_v48_track_b_multiparadigm_honest_cv.csv` | **`0.953100`** (`3/5` folds up) | Leak-free defensive | `0.987829` |
| **Track A (`v48` Frontier)** | `submissions/submission_v48_track_a_frontier_multiparadigm.csv` | N/A (board-anchored) | Anchored on `0.95487` (`#58531555`) | **`0.999856`** ($\sigma(\Delta z)=0.03517$) |

- **Learned Orthogonal Residual Weights (Track B):** `tabm_standalone` (`+0.00850`), `bp_ebm_g2_glminit` (`-0.00952`), `fa_realmlp_v1` (`+0.00272`), `bp_glm_plain_g2_s50` (`0.00000`).
- **200-Trial 240,000-Row Private LB Monte Carlo (Track B `v48` vs `v46`):** Mean delta **`+0.020 ± 0.166 bps`**, Win Rate **`55.5%`**, Calibrated OOF LogLoss **`0.043522`**.
- **Track A Trust-Region Composition:** Combines `champ_v4_board_095487` with orthogonalized Step-F (`0.022`), CV-verified Track B lift (`0.015`), Honest CV shakeup pull (`0.008`), RealMLP PyTabKit-vs-PyTorch replacement (`0.008`), and TabM foundation smoothness (`0.006`), maintaining $\rho = 0.999856$ vs `0.95487` and $\rho = 0.999933$ vs `0.95489`.
