# Playground Series S6E11 — Full Codebase Review & Dual-Track Top-10 Public + Private LB Blueprint (v54 Loop Engineering & Swarm Command)

**Date:** 2026-11-22  
**Competition:** [Kaggle Playground Series Season 6 Episode 11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Evaluation Metric:** ROC AUC (699,960 train / 299,984 test; 1.6700% fraud rate = 11,689 frauds; 20% Public ~60k / 80% Private ~240k per [S6E11 Data](https://www.kaggle.com/competitions/playground-series-s6e11/data) and [124 Voices + the Top Rebuilt](https://www.kaggle.com/code/busyaprime/s6e11-124-voices-the-top-rebuilt-lb-0-95465))  
**Deadline:** 2026-11-30 23:59 UTC (8 days remaining; 10 submissions/day)  
**Audited Git Commit:** `ba1d7fd` (`main`, post-promotion of `v53` dual-track swarm champion)  
**Worktree Branch:** `docs/v54-dual-top10-swarm-review` (merged cleanly to `main`)  

---

## 1. Executive Summary & Live Empirical Verdict (`ba1d7fd`)

A full line-by-line review of the repository at `ba1d7fd`—including `src/swarm_loop_v53_dual_top10_engine.py`, `reports/v53_swarm_dual_top10_results.json`, `CHAMPION.json`, `src/features.py`, `src/guardrails/pipeline_auditor.py`, `harness2/profiles/playground-series-s6e11.json`, and the on-disk OOF model banks (`data/ladder_vault/oof_bank/manifest.csv`, `data/external/busyaprime_33_members/manifest.csv`, `data/fraud_artifacts/wide_lm_stack_members.csv`)—uncovered a **critical regression in the just-promoted `v53` champion**:

| Track / Submission Slot | Active Queued File (`CHAMPION.json` at `ba1d7fd`) | Empirical Nested OOF AUC | Live Public LB / Anchor | Forensic Audit Verdict |
|---|---|---|---|---|
| **Submission 1 — Track A (Public LB Top-10)** | `submissions/submission_v53_track_a_public_top10.csv` (`submission.csv`) | External Replay + `v53` Residual | `0.95521` anchor (`#58589264`, Rank #32 / 2,403; Top-10 cutoff `0.95529`, +0.8 bps gap) | **HOLD UPLOAD:** Injects an **unprojected, degraded `-7.54 bps` Track B residual** onto `v50` (`rho=0.999984`, `sigma=0.025152`), risking a flat or negative LB move. |
| **Submission 2 — Track B (Private LB Top-10)** | `submissions/submission_v53_track_b_private_top10.csv` | **`0.951813`** (`-7.542 bps` vs `wide_lm_stack` `0.952565`; **`0.0%` win rate**, `z = -4.439` on 250-trial 240k MC) | Pending upload (replaces broken `v48` `0.95247`) | **CRITICAL REGRESSION:** Do **not** submit `v53` Track B as-is. Uniform `1/m` L2 shrinkage (`l2_reg=0.05`) pinned all 15 weights to `[0.057, 0.083]`, starving `wide_lm_stack` (`8.07%`) while forcing `6.03%` onto weak `tabm_standalone` (`0.9373`)—and `v53` ignored **60+ stronger `0.9497–0.9515` OOF models already on disk**. |

### Why Two Strictly Differentiated Submissions Are Mandatory
Public S6E11 "ladder" notebooks (`0.95388 → 0.95432`) fitted linear models to ~69–76 scored public submissions (~60k public rows), trading **3 to 5 points of nested CV loss per +1 point of public LB gain**—for example, `0.95388 → 0.95417` gained +29 public points while **dropping −70 nested OOF points**, and over-stepped neural corrections (`w=0.15` TabM) lost **−12.47 OOF points** despite peaking on Public LB ([S6E11 LM Ladder | LB 0.95432](https://www.kaggle.com/code/goodpjw2008/s6e11-lm-ladder-ladder-meets-stack-lb-0-95432?scriptVersionId=370559594); [S6E11 | 124 Voices + the Top Rebuilt](https://www.kaggle.com/code/busyaprime/s6e11-124-voices-the-top-rebuilt-lb-0-95465)). To win Top 10 on **both** leaderboards:
- **Submission 1 (Track A — Public LB Top 10, target `0.95535–0.95570+`)**: Keep `v50` (`0.95521`) + fold-verified 4-zone suppression (16,730 rows) as the base, and inject **only positive-CV (`z > 2.0`), OLS-projected orthogonal residuals** from a repaired `v54` Track B + regime-conditioned Level-2 meta-stacker (zero binary LB probing).
- **Submission 2 (Track B — Private LB Top 10, target `0.95380–0.95460+` true leak-free OOF)**: Maintain **0% Public LB feedback**, **0% hard zero-zone clipping** (use soft Empirical-Bayes dampening only), fix the 6 `v53` defects immediately (free CPU recovery above `0.95290+` OOF using models already on disk), and then bundle missing high-ROI paradigms (**Target-First GPT-2**, **GLM-Start Boosters** with new forensics + original 20k features, **TabICL v2**, **`XGBRanker` `rank:pairwise`**, **LightGBM GPU `linear_tree`**, and **fold-isolated soft pseudo-labeling**) to survive and surge through the 80% Private LB shakeup.

---

## 2. Forensic Audit: 6 Verified Codebase Defects Blocking Top 10 (`ba1d7fd`)

### Defect 1 (CRITICAL): Uniform `1/m` L2 Shrinkage (`l2_reg=0.05`) Destroyed `v53` Track B by `-7.542 bps` (`src/swarm_loop_v53_dual_top10_engine.py:191-211`)
- **Exact Code:**
  ```python
  w0 = np.full(m, 1.0 / m, dtype=np.float64)
  reg = 0.5 * l2_reg * float(np.sum((w - w0) ** 2))
  ```
- **Empirical Proof (`reports/v53_swarm_dual_top10_results.json`):** Mean binary cross-entropy on S6E11's 1.67% fraud rate is `~0.0435`. Because `l2_reg = 0.05` shrinks weights toward uniform `1/15 = 0.0667`, the penalty overwhelmed the logloss gradient and pinned every model weight inside **`[0.0573, 0.0833]`** (`wide_lm_stack` got only `0.0807`, while `tabm_standalone` got `0.0603` and `rmlp_allcat` `0.946397` got `0.0573`). Result: Track B dropped from `0.952565` (`wide_lm_stack`) to **`0.951813` (`-7.542 bps`, `z = -4.439`, `0.0%` win rate over 250 trials)**.
- **v54 Fix:** Replace uniform-center `l2_reg=0.05` with a 50/50 blend of:
  1. **Nested L2 Logistic Regression (`C=0.01`, `newton-cholesky`)** on fold-fit rank-logit / clipped-logit meta-features (proven in [S6E11 | 124 Voices + the Top Rebuilt](https://www.kaggle.com/code/busyaprime/s6e11-124-voices-the-top-rebuilt-lb-0-95465)); and
  2. **Non-Negative Caruana Hill Climbing** optimizing ROC-AUC directly on held-out folds ([The Kaggle Grandmasters Playbook - NVIDIA](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/); [Matt-OP/hillclimbers](https://github.com/Matt-OP/hillclimbers)) with L2 penalty centered at `0` (`1e-5`–`1e-3`), never `1/m`.

### Defect 2 (CRITICAL): `v53` Skipped 60+ Stronger `0.9497–0.9515` OOF Models Already Sitting on Disk (`src/swarm_loop_v53_dual_top10_engine.py:160-176`)
- **Verified Disk Inventory:** `v53` loaded `rmlp_allcat` (`0.946397`), `rmlp_te_s2` (`0.947621`), and `tabm_standalone` (`0.9373`), while completely ignoring far stronger, already-computed leak-free OOF+test pairs on disk:
  - **`data/ladder_vault/oof_bank/manifest.csv`:** `gb_bag5` (**`0.951506`** GLM-boost LightGBM), `gb_bag10` (**`0.951496`**), `gbx_bag5` (**`0.951458`** GLM-boost XGBoost), `gbc_bag3` (**`0.951258`** GLM-boost CatBoost), `gbn_bag5_w512` (**`0.951223`** GLM-boost PyTorch MLP), `gbn_bag5_w128` (**`0.951220`**), `gbe_bag3` (**`0.951149`** GLM-boost EBM), `realmlp_dig_s2` (**`0.948671`**, +22.7 bps over `rmlp_allcat`), `ebm_i25_bag4` (`0.950262`).
  - **`data/external/busyaprime_33_members/manifest.csv` (`oof.npy` / `test.npy`):** `lgb_g2_plaininit_l4` (**`0.951085`**), `lgb_g2_glminit_l4` (**`0.950885`**), `xgb_g2_glminit` (**`0.950775`**), `ebm_g2_glminit` (**`0.950591`**), **`tabm_dl` (`0.949703`, +124 bps stronger than `tabm_standalone`!)**, and **`rmlp2_dl_hier` (`0.949669`)**.
- **v54 Fix:** Ingest all non-redundant top-tier orthogonal families from `oof_bank` and `busyaprime_33_members/oof.npy` (`gb_bag5`, `gbx_bag5`, `gbc_bag3`, `gbn_bag5_w512`, `gbe_bag3`, `tabm_dl`, `rmlp2_dl_hier`, `realmlp_dig_s2`, `tabpfn_100k`, `megayak_lm`, `wide_lm_stack`, plus our 10-fold custom trainers) into `v54` immediately—**0 GPU minutes required** to push Track B cleanly above `wide_lm_stack` (`0.952565`).

### Defect 3 (CRITICAL): Transductive Global `rank_u(oof)` Leakage & Train/Test CDF Drift (`src/swarm_loop_v53_dual_top10_engine.py:49-55, 183-184`)
- **Exact Code:** `"z_oof": dual_space_score(oof)` and `"z_test": dual_space_score(te)` rank all 699,960 training rows globally **before** outer CV splitting and rank the 299,984 test rows on an independent test CDF.
- **v54 Fix:** Fit empirical CDF quantiles strictly on `tr_m` (`np.searchsorted(sorted_tr, x) / len(tr)`) and transform `va_m` + `te`, or use **clipped raw-logit (`clip(p, 1e-15, 1-1e-15)` → `logit` clipped to `±30`)** as proven in [1st Place S6E10](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/1st-place-tfms-and-llms-with-tabular-data) and [1st Place S6E3](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm).

### Defect 4 (HIGH): Unprojected Scale Mismatch in Track A Residual Injection (`src/swarm_loop_v53_dual_top10_engine.py:291-304`)
- **Exact Code:** `r_oof_raw = oof_tb_eb - wlm_z_oof` subtracts standard-normal `wlm_z_oof` (mean `0`, std `1.0`) from Platt-calibrated log-odds `oof_tb_eb` (mean `≈ -4.1`, std `≈ 2.5`), turning `r_oof_raw` into `~1.5 * wlm_z_oof` rather than the true orthogonal residual.
- **v54 Fix:** Fit OLS `oof_tb_eb ≈ a + b * wlm_z_oof` strictly on training folds, compute `r_oof = oof_tb_eb - (a + b * wlm_z_oof)`, apply `(a, b)` verbatim to test, and **block Track A injection unless Track B beats `wide_lm_stack` with `z > 2.0`**!

### Defect 5 (HIGH): Premature Promotion Gate Bypass in `ba1d7fd` (`CHAMPION.json` & `src/guardrails/pipeline_auditor.py`)
- **Exact Defect:** `ba1d7fd` promoted `v53` to `CHAMPION.json` with `"leak_free_cv_score": 0.95310` and `"expected_public_score": 0.95360` despite `v53` Track B scoring `0.951813` (`-7.542 bps`, `0.0%` MC win rate) and loosened `max_rho` in `pipeline_auditor.py` from `0.99995` to `0.99999` so `0.999984` would pass.
- **v54 Fix:** Add a hard `audit_mc_significance(mean_delta_bps, z_score, win_rate_pct)` gate in `src/guardrails/pipeline_auditor.py` requiring `oof_auc > 0.952565`, `z_score >= 2.0`, and `win_rate_pct >= 65.0%` before any Track B file can be written to `CHAMPION.json` or injected into Track A.

### Defect 6 (HIGH): 7 Curated Forensics Features in `src/features.py` Are Unwired From All Trainers (`grep` verified)
- **Exact Finding:** Across the entire `src/` directory, **only `src/train_fast_baseline.py:12`** imports `engineer_features` from `src/features.py`. None of the 10-fold neural, CatBoost REA, Bipartite GLM, or playbook trainers use the 7 newly added forensics features (`ratio_vel_to_hrs`, `poly_cubic_mrk_vel_hrs`, `is_high_risk_cat`, `domestic_stealth_fraud_index`, `amount_to_age_ratio`, `d1_velocity`, `d1_merchant_risk`).

---

## 3. What Else Can Push Both Tracks Into Top 10? (6 High-ROI Untapped Levers)

Cross-referencing our codebase against verified 2025–2026 Kaggle Playground S6E11, S6E10, S6E3, S6E5, and S6E9 winning solutions reveals **6 major untapped levers**:

1. **Exploit the True Synthetic Generator — GReaT (GPT-2) "Storyteller" & Token-Prefix FE:**
   - Chris Deotte's S6E10 1st-place analysis proved modern Kaggle Playground datasets exhibit **GReaT (GPT-2)** fingerprints—3-digit numbers tokenize as 1 token while 4-digit numbers split into 2 prefix-sharing tokens, and the **target label is generated first** ([1st Place S6E10 - TFMs and LLMs with tabular data!](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/1st-place-tfms-and-llms-with-tabular-data)). In S6E11, 2 fine-tuned GPT-2 LMs (`0.9500–0.9504` OOF) took the **2 largest stack weights** (+5.5 bps nested CV, 5/5 folds up) ([S6E11 | 124 Voices + the Top Rebuilt](https://www.kaggle.com/code/busyaprime/s6e11-124-voices-the-top-rebuilt-lb-0-95465)).
   - *Action:* Train a canonical 10-fold **Target-First GPT-2 ("Storyteller")** averaging $\log P(x \mid y=1) - \log P(x \mid y=0)$ over 20–30 column permutations, and add **GPT-2 BPE token-prefix OOF TE** + **`d1–d4` / `frac100` / `mod10` / `mod100` / round-number flags (`frac < 0.005`)** + character n-gram TF-IDF on stringified floats ([1st Place S6E3 - KGMON Playbook](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm)).

2. **Original 20,000-Row Dataset Manifold Features (Zero-Leakage Snap, cKDTree, DAE):**
   - S6E11 is generated from the 20,000-row **Credit Card Fraud Detection 2026** dataset (339 frauds, ~1.7%) ([Predicting Credit Card Fraud | Kaggle Data](https://www.kaggle.com/competitions/playground-series-s6e11/data)). In S6E3, the highest-ROI original-data integrations were **snap features** (nearest original float + `snap_diff`), **zero-leakage original target priors**, **`cKDTree` nearest-original-row label lookup**, and **DAE reconstruction error** trained solely on the original manifold ([1st Place S6E3 - KGMON Playbook](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm)).
   - *Guardrail:* **Never clip IQR outliers** (`merchant_risk_score` and `velocity_score` outliers carry ~10.00% and 9.26% fraud density) and **never variance-prune the 4 ultra-sparse booleans** (`is_ai_generated_scam_attempt`, `billing_shipping_mismatch`, `ip_country_mismatch`, `is_foreign_transaction`, up to 9.88x risk lift) ([Top 4 Crucial Insights (S6E11)](https://www.kaggle.com/discussions/general/755737)).

3. **GLM-Start Boosters (`base_margin`) + Diverse Objectives (`XGBRanker` `rank:pairwise`, LGBM GPU `linear_tree`):**
   - Because S6E11's target process is largely additive/logistic-like ([Predicting Credit Card Fraud (PS-S6E11)](https://www.kaggle.com/code/oguzuzan/predicting-credit-card-fraud-ps-s6e11)), **GLM-Start Boosters** (`gb_bag5` `0.951506`) are the #1 non-LM single models ([S6E11 | 124 Voices](https://www.kaggle.com/code/busyaprime/s6e11-124-voices-the-top-rebuilt-lb-0-95465)).
   - *Action:* Train our own canonical 10-fold Spline+Digit+Original-Snap GLM, then pass its OOF logit as `base_margin`/`init_score` into: (a) **CatBoost Oblivious** (depth 4–5 + explicit pre-binned numeric pair interactions `a_bin * 9 + b_bin`), (b) **LightGBM GPU `linear_tree=true`** & **DART** ([LightGBM 4.7 Parameters](https://lightgbm.readthedocs.io/en/latest/Parameters.html)), and (c) **XGBoost `max_bin=16000`** + **Platt-scaled `XGBRanker` (`objective="rank:pairwise"`)** to optimize concordant-pair ordering directly ([1st Place S6E3](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm); [XGBoost Parameters](https://xgboost.readthedocs.io/en/latest/parameter.html)).

4. **Full-Context In-Context Foundation Models (`TabICL v2` + `TabPFN-3.5`) & Retrained `TabM` / `RealMLP`:**
   - **TabICL v2** uses two-stage column-then-row QASSMax attention to scale up to **500,000 rows without subsampling** ([TabICL (arXiv:2502.05564)](https://arxiv.org/html/2502.05564v2)), eliminating TabPFN v2's 10k–30k context cap. **TabPFN-3.5** was the #1 non-GPT model weight in S6E10 ([TabPFN-3 Technical Report](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_3_model_report.pdf); [1st Place S6E10](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/1st-place-tfms-and-llms-with-tabular-data)).
   - Retrain **TabM (`k=32` BatchEnsemble + PLR)** ([arXiv:2410.24210](https://arxiv.org/abs/2410.24210)) and **RealMLP (PyTabKit `max_one_hot_cat_size=16`, `n_ens=8`)** ([arXiv:2407.04491](https://arxiv.org/html/2407.04491v3); [Top 10 CPU Blend](https://www.kaggle.com/code/sriram00777/s6e11-top-10-cpu-blend-eda-lb-0-95422)) with the 7 forensics + original-snap features wired in.

5. **Strictly Fold-Isolated Soft Pseudo-Labeling (Knowledge Distillation on 299,984 Test Rows):**
   - Adversarial train-vs-test AUC is **0.49547** ([0.95286 Public AUC](https://www.kaggle.com/code/muhammadshoaibaltaf/0-95286-public-auc-credit-card-fraud-detection/notebook)), confirming stationarity. Generate **$K$ fold-specific soft probability teachers** strictly from `train[fold != f]`, append soft-labeled test rows ONLY to `X_train_aug` inside fold `f`, and evaluate strictly on untouched `X_valid`—avoiding the S6E5 pre-split leakage trap ([S6E5 Writeup](https://www.kaggle.com/competitions/playground-series-s6e5/writeups/f1-pit-stop-solution); [NVIDIA Grandmasters Playbook](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/); [Label Smoothing in Disguise? (arXiv:2611.01065)](https://arxiv.org/html/2611.01065v1)).

6. **Regime-Conditioned Level-2 Meta-Stacker & Top-10% Hard-Pair AUC Fine-Tuning:**
   - Feed clipped raw-logit + fold-fit probit meta-features, cross-paradigm disagreement (`TabM - GBDT`, `GPT2 - GBDT`, `RealMLP - GBDT`, row-wise $\sigma$/IQR), and the verified error-cohort drivers (`cvv_retry_count` $Z=+2.00$, `ip_country_mismatch` $Z=+1.38$, `merchant_risk_score` $Z=+1.17$, `domestic_stealth_fraud_index` $Z=-1.78$) into a heavily regularized depth-2 EBM / L2-Logistic Level-2 combiner, followed by smooth pairwise AUC fine-tuning on the top-10% risk tail.

---

## 4. Dual-Track Top-10 Blueprint (Two Distinct Winning Submissions)

| Dimension | Submission 1: Track A (Public LB Top-10) | Submission 2: Track B (Private LB Top-10) |
|---|---|---|
| **Target Score** | **`0.95535–0.95570+` Public LB** (Solid Top 10; closing +0.8 bps gap from `0.95521`). | **`0.95380–0.95460+` True Leak-Free OOF** (0% Public LB feedback) → **Private Top 10** on the 80% split (~240k rows). |
| **Core Model Stack** | `v50` Step K 152-member frontier (`0.95521`) + verified `v54` OLS-projected orthogonal residual from Track B. | Full canonical-fold multi-paradigm bank: Disk GLM-Start Boosters (`gb_bag5`, `gbx_bag5`, `gbc_bag3`, `gbn_bag5_w512`, `gbe_bag3`) + `tabm_dl` (`0.9497`) + `rmlp2_dl_hier` (`0.9497`) + `wide_lm_stack` + bundled new 10-fold Target-First GPT-2, TabICL v2, `XGBRanker`, LGBM `linear_tree`. |
| **Meta-Stacker** | Dual-space Probit ($\Phi^{-1}$) + Winsorized Logit + **OLS-Projected Trust-Region Injection** ($\sigma(\Delta z) \le 0.04$, $\rho \in [0.9990, 0.99995]$) + Regime-Conditioned L2. | 50/50 blend of **Nested L2 Logistic (`C=0.01`, `newton-cholesky`)** on clipped raw-logit (`±30`) + **Non-Negative Caruana Hill Climbing** (direct ROC-AUC, zero `1/m` shrinkage bias). |
| **Zero-Fraud Zones** | Fold-verified 4-zone suppression (16,730 rows, `train_fraud == 0` in all folds). | **Soft Empirical-Bayes Log-Odds Dampening ONLY** (never hard-zero; avoids `-2.5 bps/row` private FN catastrophe). |
| **Promotion Gate** | Blocked unless Track B passes `z >= 2.0` vs `wide_lm_stack` and `|ρ_oof - ρ_test| <= 0.005`. | `shrink_eb == 0.0`, `oof_auc > 0.952565`, `z >= 2.0` & `win_rate >= 65%` on 250-trial 240k MC, `|ρ_oof - ρ_test| <= 0.005`. |

---

## 5. Loop Engineering & Swarm Command Execution Plan (`v54`)

### 5.1 4-Worker Swarm Command Architecture (Bundled GPU Resource Guard)
1. **Swarm Worker 1 (`@v54-cpu-recovery`, 0 GPU — Immediate Today):** Patch Defects #1–#5 into `src/swarm_loop_v54_dual_top10_engine.py` (ingest top on-disk `oof_bank` + `busyaprime_33_members` models including `gb_bag5` `0.9515` & `tabm_dl` `0.9497`; replace `l2_reg=0.05` uniform prior with nested `C=0.01` Logistic + Non-Negative Caruana Hill Climbing; fold-fit ECDF / clipped-logit; OLS-projected Track A residual; enforce `z >= 2.0` promotion gate). Run locally in ~60s and verify immediate Track B lift above `0.952565` OOF (`>= 0.95360+` Public LB).
2. **Swarm Worker 2 (`@features-orig`, CPU):** Upgrade `src/features.py` with original 20k `snap_val`/`snap_diff`, `cKDTree` priors, original-manifold DAE error, and GReaT `d1–d4`/BPE-prefix encodings; wire `engineer_features` into all training scripts and verify `+1.5–3.0 bps` CV lift locally before GPU launch.
3. **Swarm Worker 3 (`@bundled-gpu-release`, Single Bundled GPU Sweep):** Train canonical 10-fold OOF+test for: (a) Spline-GLM + GLM-Start CatBoost Oblivious / LGBM GPU `linear_tree` / XGB `max_bin=16000`, (b) Platt-scaled `XGBRanker` (`rank:pairwise`), (c) retrained `TabM` + `RealMLP`, (d) `TabICL v2` (500k native context), (e) **Target-First GPT-2 ("Storyteller")**, plus 1 round of strictly fold-isolated soft pseudo-labeling.
4. **Swarm Worker 4 (`@meta-verifier`, CPU + Harness²):** Train depth-2 regime-conditioned Level-2 meta-learner + top-10% hard-pair AUC fine-tuning, run 70% 10-fold CV + 30% 100%-train refit bagging on Track B, execute 250-trial 240k MC + `pipeline_auditor.py` + `check_submission.py` + `check_champion.py`.

### 5.2 Exact Runnable Loop Engineering & Swarm Commands (Worktree Workflow)

```bash
# 1. Spawn isolated worktree for v54 CPU recovery & guardrail hardening
git worktree add .worktrees/feat-v54-dual-top10-swarm -b feat/v54-dual-top10-swarm main

# 2. Run v54 Dual-Track Swarm Engine (CPU recovery using full on-disk OOF banks)
.venv/bin/python src/swarm_loop_v54_dual_top10_engine.py --command swarm --track both

# 3. Run Harness² Keep-Prune autonomous loop with the s6e11 profile
.venv/bin/python tools/harness/run_harness2.py --check-only
ENABLE_HARNESS2=1 .venv/bin/python tools/harness/run_harness2.py --enable \
  --solver-model vertex/gemini-2.5-pro \
  --improver-model vertex/gemini-2.5-pro \
  --judge-model gemini-2.5-flash

# 4. Mandatory Keep/Prune Verification Gates before Champion Promotion or Merge
.venv/bin/ruff check src/ tools/
.venv/bin/python tools/checks/check_submission.py --file submissions/submission_v54_track_a_public_top10.csv
.venv/bin/python tools/checks/check_submission.py --file submissions/submission_v54_track_b_private_top10.csv
.venv/bin/python tools/checks/check_champion.py
.venv/bin/python tools/checks/check_secrets.py
```

### 5.3 8-Day Execution Schedule (2026-11-22 → 2026-11-30 23:59 UTC)

| Days | Primary Focus | Daily Quota (A / B) | Concrete Exit Gate |
|---|---|---|---|
| **Nov 22–23 (Days 1–2)** | **Immediate CPU Fix (`v54`):** Fix Defects #1–#5 (drop uniform `1/m` shrinkage, ingest `oof_bank` + `busyaprime` top models, OLS-projected Track A residual, enforce `z >= 2.0` gate). | 3 / 3 | Track B recovers from `0.951813` OOF → **`>= 0.95290+` OOF / `>= 0.95360+` LB**; Track A breaks **`0.95529+` (Top 10 Public)**. |
| **Nov 24–26 (Days 3–5)** | Wire `src/features.py` (7 forensics + original 20k snap/cKDTree/DAE + GReaT digits/BPE) into bundled 10-fold GPU release (`GLM-Start`, `XGBRanker`, `TabM`, `RealMLP`, `TabICL v2`, `Target-First GPT-2`). | 3 / 4 | Track B leak-free 10-fold OOF breaks **`0.95370+`**; Track A reaches **`0.95545+`**. |
| **Nov 27–28 (Days 6–7)** | Strictly fold-isolated soft pseudo-labeling (1 round) + regime-conditioned Level-2 meta-learner + top-10% hard-pair AUC fine-tuning + soft EB zero-zone ablation. | 4 / 3 | Track A reaches **`0.95555–0.95570+`**; Track B reaches **`0.95400+` true OOF** (`z > 3.0` on 240k MC). |
| **Nov 29–30 (Days 8–9)** | 70% 10-fold CV + 30% 100%-train refit bagging on Track B, full guardrail & adversarial drift audit, freeze `CHAMPION.json`, lock Final 2 on Kaggle. | 2 / 2 | **Final 2 Locked:** Track A (Public Top-10 Frontier) + Track B (Shakeup-Proof Private Top-10). |

---

## 6. Multi-Level Verification & Human Review Notes

- **Level 1 (Local Codebase & Empirical Grounding):** Verified directly against `ba1d7fd` (`CHAMPION.json`, `reports/v53_swarm_dual_top10_results.json`, `src/swarm_loop_v53_dual_top10_engine.py`, `src/features.py`, `src/guardrails/pipeline_auditor.py`, `harness2/profiles/playground-series-s6e11.json`, `data/ladder_vault/oof_bank/manifest.csv`, `data/external/busyaprime_33_members/manifest.csv`, `data/fraud_artifacts/wide_lm_stack_members.csv`).
- **Level 2 (Git Worktree Hygiene):** Authored inside isolated git worktree `.worktrees/v54-dual-top10-swarm-review` (`docs/v54-dual-top10-swarm-review`), committed, merged cleanly into `main`, and temporary worktree removed.
- **Human Review Note (Do Not Upload `v53` Yet):** Hold uploading the queued `submission_v53_track_b_private_top10.csv` (`0.951813` OOF, `-7.542 bps`, `0.0%` MC win rate) and `submission_v53_track_a_public_top10.csv` until Swarm Worker 1 patches Defects #1–#5 into `v54` (estimated 5 minutes of CPU work, zero GPU cost).
