# Reference Guide: REA Synthetic Generator Forensics & Submission Quota Management

**Date:** 2026-11-15  
**Document:** `reports/learn/2026-11-15_rea-generator-forensics-and-submission-quota-guide.md`  
**Repository:** `playground-series-s6e11`  

---

## 1. Overview

This document formalizes the reusable behaviors, statistical screening protocols, and execution guardrails learned during the optimization of models for **Kaggle Playground Series Season 6 Episode 11 (`playground-series-s6e11`)**.

---

## 2. REA Synthetic Generator Forensics Protocol

Synthetic tabular datasets generated via deep generative models (such as CTGAN, TVAE, and Gaussian Copula) exhibit structural artifacts and mode collapse that default gradient boosted trees (LightGBM, XGBoost, CatBoost) overlook due to greedy orthogonal continuous partitioning.

### 2.1. Decimal Quantization Screening Formula
For any continuous feature $x \in \mathbb{R}$, extract the first decimal modulo (tenths place):
$$d_1(x) = \left\lfloor |x| \pmod{1} \times 10 \right\rfloor \in \{0, 1, \dots, 9\}$$

Test for statistical association with the binary target $y \in \{0, 1\}$ using Pearson's chi-squared test on the $10 \times 2$ contingency table:
$$\chi^2 = \sum_{i=0}^9 \sum_{j=0}^1 \frac{(O_{ij} - E_{ij})^2}{E_{ij}}$$

- If $p < 10^{-10}$, the feature carries significant generator artifact leakage.
- In `playground-series-s6e11`:
  - `merchant_risk_score`: $\chi^2 = 1547.0, p = 0.00$
  - `velocity_score`: $\chi^2 = 1038.4, p = 8.90 \times 10^{-218}$
  - `hours_since_last_txn`: $\chi^2 = 276.6, p = 2.41 \times 10^{-54}$
- Interaction pairs (e.g. $d_1(\text{merchant\_risk}) \times 10 + d_1(\text{velocity})$) yield strong standalone discrimination (OOF AUC $> 0.625$).

### 2.2. Empirical Bayes Repeated Value Smoothing
When numerical features (such as `account_balance_usd`) have high duplicate rates across train and test:
1. Identify unique value collision frequency.
2. For each unique value $v$ with count $n_v$ and observed positive rate $\bar{y}_v$, calculate the shrinkage posterior:
$$\hat{p}(v) = \frac{n_v \bar{y}_v + m \mu_0}{n_v + m}$$
where $\mu_0$ is the global base rate and $m$ is the prior smoothing strength (typically $m \in [30, 50]$).
3. Always compute out-of-fold to prevent target leakage.

### 2.3. Neural Disagreement Vector Injection
To capture non-tree inductive bias without sacrificing GBDT calibration:
$$\Delta_{\text{neural}} = \text{logit}(\text{PyTabKit\_RealMLP}) - \text{logit}(\text{PyTorch\_RealMLP})$$
$$z_{\text{blend}} = z_{\text{ref}} + w \cdot \Delta_{\text{neural}}$$
where $w \approx 0.18$ was empirically verified on the live Kaggle leaderboard.

---

## 3. Daily Submission Quota Protocol

Kaggle limits submissions to **10 per team per day**, resetting daily at **00:00 UTC**.

When working autonomously:
1. **Pre-check Quota:** Query `kaggle.search_competition_submissions` before uploading. Count entries with timestamps corresponding to the current UTC day.
2. **Handle 10/10 Exhaustion Gracefully:**
   - If the API returns `Submission not allowed: Your team has used its daily Submission allowance (10) today`:
     - Do not trigger error alerts or abort.
     - Prime the best candidate into the project's root `submission.csv`.
     - Run all local validation checks (`check_submission.py`, `check_champion.py`, `check_secrets.py`).
     - Calculate and log the exact hours remaining until 00:00 UTC reset.
