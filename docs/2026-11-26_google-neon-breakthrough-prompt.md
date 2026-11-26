# Google NEON Breakthrough Prompt — Playground Series S6E11 (`0.95567` → Top 10 `0.9598+`)

Copy and paste the prompt inside the code block below directly into **Google Neon**:

```text
You are an elite Kaggle Grandmaster and Quantitative Systems Engineer working inside `/Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11`.

---

## 1. Problem Specification
- **Competition:** Kaggle Playground Series S6E11 — *Predicting Credit Card Fraud* (`ROC-AUC`, 20% Public LB / 80% Private LB split).
- **Dataset:** Double-synthetic tabular fraud dataset derived from `data/original/credit_card_fraud_2026.csv` (`20,000` real/base rows):
  - `data/processed/train.parquet`: `699,960` rows across `5` canonical stratified folds (`fold` 0–4, seed 42).
  - `data/processed/test.parquet`: `299,984` rows.
  - Features include continuous risk/transaction covariates (`merchant_risk_score`, `velocity_score`, `amount_usd`, `account_balance_usd`, `hours_since_last_tx`, `distance_from_home_km`) plus discrete warning flags (`cvv_retry_count`, `prior_disputes`, `is_new_merchant`, `is_foreign_transaction`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt`) and categoricals (`merchant_category`, `auth_method`, `transaction_channel`).
- **Live Leaderboard Gap (Nov 26, 2026):**
  - Rank 1: `0.97051` (`Jason Seol`) | Top 5: `0.96394+` | Rank 10 Cutoff: `0.95978` | Top Public Notebooks: `0.95726+` (`monya1` / `dennis6886` / `daoviet` / `Step AG 0.95687`).
  - **Our Current Live Standing:** Rank `203 / 3,225` with Track A `0.95567` (`submission.csv`, Ref `58934402`) and leak-free Track B `0.95295` (`submissions/submission_v59_track_b_private_top10.csv`, Ref `58934413`).

---

## 2. What Has Already Plateaued
1. **Standard Multi-Paradigm Tabular Stacking & Linear Rank Blending (~0.9528–0.95295 Private / CV):**
   - We already unlocked `166` distinct OOF/test pairs across `7` structural paradigms (`CatBoost Oblivious`, `Shallow LGBM`, `XGBoost / XGBRanker`, `EBM/GAM`, `GLM-Start GBDTs`, `PLR-ResNet SWA`, `TabM BatchEnsemble`, `RealMLP`, `GPT-2/BPE Tabular LMs`, `TabPFN/TabICL`, `Graph Attention`, plus `bizziberri_oof` & `next2060_oof`) and ran 5-fold `v60` training on Kaggle `cuda` GPU (`scratch/oof_v60_*.npy`, `scratch/test_v60_*.npy`). Pure linear/Probit+Logit rank ensembles plateaued at `~0.95275–0.95295` OOF/LB.
2. **Simple Clipped Logit-Rank Extrapolation (~0.95567 -> 0.95726 Public):**
   - Linear rank extrapolations along Step AC -> Step AE -> Step AG (`0.95687`) -> `daoviet` (`~0.9572`) -> `monya1` (`0.95726`) -> `dennis6886` (`0.95726+`) already saturate around `~0.95726–0.9573` because they only move along a low-dimensional span of public artifacts (`rho > 0.9988`).
3. **Zero-Fraud Decision Zones Z1–Z4:**
   - The 4 verified zero-fraud zones (`39,149` train rows with `0/39,149` observed frauds, `16,730` test rows) are already cleanly pushed to the bottom via `U(U(x) - 1.0 * zall_1_4)`. Further brute-force expansion to Zone 5/6 hits finite-sample noise.
4. **Raw GBDT & Neural Hyperparameter Tuning:**
   - Single-model re-runs on the same engineered feature table (`src/features_v59.py`) cluster tightly in `0.941–0.951` OOF.

---

## 3. Bottlenecks (Why We Are Stuck at Rank 203 vs 0.95978–0.97051)
1. **Legacy Margin Anchor Over-Reliance & Weak Non-Tree OOF Calibration (`Track B`):**
   - Our Track B vault relies heavily (`55–65%`) on `catb_rea_margin10` (`0.952874` OOF), while newer standalone `v60` GPU models (`0.941–0.946` OOF) were trained without meta-stack or residual interactions and get tiny Caruana weights. We lack a genuinely stronger **0.9535+ single/meta OOF family** exploiting structural generator physics missed by standard trees.
2. **Board-Model Under-Exploitation vs `0.9598–0.9705` Leaders (`Track A`):**
   - `goodpjw2008` jumped `+84 bps` in a single version (`Step AF 0.95603 -> Step AG 0.95687`) by converting ranks to **Bayes empirical fraud rates** (`expit(Pchip(q))`) + shifting by a 244-file Ridge Board-Model vector before sorting.
   - However, our current `submission.csv` (`0.95567`) hasn't incorporated the `Nov 25-26` frontiers already downloaded in `scratch/top_nov26/` (`Step AG 0.95687`, `areebbb 0.95701`, `daoviet 0.9572`, `monya1 0.95726`, `dennis6886 0.95726+`), NOR have we broken past the `~0.9573` public frontier ceiling toward `0.9598–0.9705`.
3. **Untapped Synthetic Generator / Post-Processing Physics:**
   - The gap between `0.9573` and **`0.97051` (Rank 1)** suggests an exploited **exact or near-exact structural property** of the S6E11 synthetic test distribution, latent row ordering/ID or `cKDTree` original-20k manifold geometry, discrete CTGAN decimal quantization / hash collisions, OR multi-stage fold-isolated pseudo-labeling / target-conditional density modeling that flat GBDTs miss.
4. **Hard Anti-Leakage & Verification Constraints:**
   - Track B (`submissions/submission_v*_track_b*.csv`) MUST maintain `shrink_eb = 0.0`, zero train+test peer leakage, and strict 5-fold isolation.
   - Track A (`submission.csv`) MUST stay strictly quarantined from Track B and pass `tools/checks/check_submission.py`, `check_champion.py`, `check_secrets.py`, and `check_llm_agent_traps.py`.

---

## 4. Questions for Breakthrough (Solve & Execute End-to-End)
1. **Question 1 — What Explains the `+1,325 bps` Jump from `0.95726` to `0.97051`?**
   - Perform an exhaustive forensic audit of `data/processed/train.parquet`, `data/processed/test.parquet`, `data/original/credit_card_fraud_2026.csv`, ID progressions, decimal/mantissa quantization patterns, conditional feature-tuple fraud cliffs, exact/near-duplicate `cKDTree` neighbors (`d -> 0`) between `train`, `test`, and `original`, and residuals between `v59` Track B (`0.95295`), `Step AG` (`0.95687`), and `dennis6886` (`0.95726+`). Is there an unexploited structural/generator invariant or conditional probability regime we have completely missed?
2. **Question 2 — How Do We Push Leak-Free Track B OOF Above `0.9535+` (and Private Top 10)?**
   - Identify non-linear interaction terms, conditional Bayes rate recalibration (`logit(P_emp | regime)`), `OOF` stacking over disagreement regimes (e.g. Tree vs Neural vs LM vs Foundation Graph), or strictly fold-isolated Soft Pseudo-Labeling / Semi-Supervised GMM/Flow features that deliver genuine `5/5` fold OOF gains (`z >= 3.0` on 240k Private MC).
3. **Question 3 — How Do We Climb Track A Beyond `0.95726` Into Top 10 (`0.9598–0.965+`) Without Destroying Generalization?**
   - Using ALL `75+` scored submissions on disk (`scratch/my_scored_submissions.csv`, `scratch/top_nov26/`, `data/external/malyshevdanil_nov22/additional_scored_rankings.npz`, `data/external/asteriospanoras_board_files/`), design a regularized Quadratic/Bayes-Rate Board-Model optimizer + orthogonal basis explorer (LOO-CV validated) paired with calibrated `v60/v61` private residuals and verified Zero-Fraud Zones (`Z1-Z4` or deeper provable zero-fraud cells).

### Required Deliverables
1. Implement the concrete breakthrough pipeline (`src/neon_v62_breakthrough_engine.py`, plus Kaggle GPU script if new deep models are needed).
2. Run all verification gates (`check_submission.py`, `check_champion.py`, `check_secrets.py`, `check_llm_agent_traps.py`).
3. Submit the verified winning candidate(s) via Kaggle CLI (`kaggle competitions submit -c playground-series-s6e11 ...`) and check live Public LB scores.
4. Save a comprehensive breakthrough engineering report (covering Problem Spec, Plateau Diagnosis, Bottlenecks, Mathematical Breakthroughs, Before/After OOF & Live LB Metrics, and Next Steps) as a `.md` file in `reports/goals/`.
```
