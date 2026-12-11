# Frontier Gap & Leaderboard Reality Check: `playground-series-s6e11`
*Modeled after Kaggle Santa 2026 Discussion #761540 — Forensic Anatomy of the Gap Between Public Frontier and #1*

---

## 1. Where We Started (Local Referee & Public Frontier)
* **Local Referee:** Stratified/Group K-Fold local CV matching Kaggle's exact evaluation metric.
* **Public Frontier:** Public GBDT blends (LightGBM + CatBoost + XGBoost) cluster within `0.0002–0.0005` of each other on the public LB.

## 2. Anatomy of the Frontier (Where the Score Goes)
* **Synthetic Data Artifacts:** Playground Series datasets are synthetically generated; the frontier gap comes from **high-order feature interactions**, **out-of-fold target encoding**, and **diverse model families** (GBDTs + Neural Tabular: TabM/ResNet/FT-Transformer) rather than hyperparameter micro-tuning.
* **Private Shakeout Risk:** As documented in `06_s6e10_private_shakeout_post_mortem_and_s6e11_playbook.md`, overfitting public LB blends causes severe private shakeout.

## 3. Controlled Probes & Dead Levers (All With Controls)
1. **Hyperparameter Micro-Tuning on Single GBDT:** *Result:* Pairwise rank correlation $\rho > 0.995$; zero real CV gain.
2. **Unregularized Target Encoding:** *Result:* Inflates local CV via target leakage while degrading public/private LB.
3. **Model Diversity (GBDT Triad + Neural Tabular + Calibration):** *Result:* True orthogonal signal ($\rho < 0.97$) that transfers reliably to holdout folds.

## 4. What This Means About the Leaders
* **Two Races:** The public-merge race is a trap of blending public notebooks with $\rho > 0.99$. Top-10 finishers win by **disciplined CV-LB alignment**, **domain/synthetic feature engineering**, and **diverse ensembling** (GBDTs + Neural nets + rank/probability calibration).

## 5. Go / No-Go & Resource Allocation Decision
* **Decision: GO (Diversity & Anti-Shakeout Focus).**
* **Action:** Enforce strict out-of-fold validation, create a dedicated `eda/` leak-audit folder, and lock two diverse submissions (1st: highest CV ensemble; 2nd: conservative regularized blend).
