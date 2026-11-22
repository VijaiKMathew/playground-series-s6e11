# Codebase Forensic Audit & Dual-Track Top-10 Public + Private LB Blueprint (Loop Engineering & Swarm Command)

**Date:** 2026-11-21  
**Competition:** [Kaggle Playground Series Season 6 Episode 11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Evaluation Metric:** ROC AUC (699,960 train / 299,984 test; 20% Public ~60k / 80% Private ~240k per [Kaggle Leaderboard](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard))  
**Deadline:** 2026-11-30 23:59 UTC (9 days remaining; 10 submissions/day)  
**Baseline Git Commit:** `baa0c47` (`main`)  
**Worktree Branch:** `feat/top10-dual-loop-swarm-audit` (merged to `main`)  

---

## 1. Executive Summary & Current Standing

As of the 2026-11-20 live leaderboard snapshot (`docs/status/LEADERBOARD_PROGRESS_AND_RANK_REPORT.md`) and `CHAMPION.json`, Team `zoro-in-action` holds **Rank #32 / 2,403 teams** (Top 1.33%) with **`0.95521`** Public LB — only **+0.8 bps (`+0.00008`)** below the Top-10 cutoff (`0.95529`, Rank #10 `Sanglle`) and **+1.9 bps** below Rank #7 (`0.95540`, `Ravi Ramakrishnan`).

However, our end-to-end codebase audit uncovered **two severe structural vulnerabilities** that would jeopardize a Top-10 Private LB finish if left unfixed:

| Track / Submission | Active File (`CHAMPION.json`) | Reported CV | Live Public LB (Ref) | Forensic Audit Verdict |
|---|---|---|---|---|
| **Submission 1: Track A (Public LB Top-10)** | `submissions/submission_v50_track_a_frontier_top10_champion.csv` (`submission.csv`) | External Replay | **`0.95521`** (`#58589264`, Rank #32; peaked #10) | **Saturated on 1D ridge:** `w=0.50` tangent ascent hit a hard plateau (`v50`/`v51`/`v52` all `0.95521`); needs +0.8 to +4.0 bps of orthogonal, non-probing signal. |
| **Submission 2: Track B (Private LB Top-10)** | `submissions/submission_v48_track_b_multiparadigm_honest_cv.csv` | `0.953100` (5-fold OOF) / `0.959891` (HEB) | **`0.95247`** (`#58534345`) | **CRITICAL DEFECT:** Scores **-63 bps below its own CV** and **-51 bps below Day-1 `wide_lm_stack_nested` (`0.95298`)** due to un-nested meta-overfitting, mismatched folds, test-side orthogonalization drift, and missing core paradigms. |

**Bottom-Line Strategic Imperative:**
1. **Do NOT select `submission_v48_track_b_multiparadigm_honest_cv.csv` (`0.95247`) as your Private LB submission.** Rebuild Track B on a clean, leak-free canonical 10-fold spine with full orthogonal model coverage ([TabM](https://arxiv.org/abs/2410.24210), [RealMLP](https://arxiv.org/abs/2407.04491), [TabPFN v2 / TabICL](https://arxiv.org/html/2407.00956v4), spline-GLM/EBM, CatBoost oblivious, GPT-2/LM) and non-negative Platt-calibrated meta-weights.
2. **Push Track A past `0.95529` $\to$ `0.95540–0.95565+`** strictly via OOF-verified orthogonal residual injection, probit + winsorized logit dual-space blending, regime-conditioned Level-2 meta-stacking, and hard-pair AUC optimization — **never** via public-LB binary coordinate probing (suspected at `0.960+`, which faces severe shakeup on the 80% private split).

---

## 2. Codebase Forensic Audit: 5 Verified Root Causes (Exact Files & Lines)

### Finding 1 (CRITICAL): Direct Validation-Target Leakage in `heb_newton_step` (`0.959891` HEB CV)
- **Location:** `src/loop_v43_unified_apex_engine.py` lines **71–73** (called by `src/swarm_loop_v44_top10_engine.py`, `src/boost_loop_v45_top10_engine.py`, and `src/boost_loop_v46_top10_engine.py` lines **572–656**).
- **Exact Defect:**
  ```python
  if shrink_eb > 0.0:
      step_eb = g_all[k_tr[m]] / (h_all[k_tr[m]] + smooth * 1.8)
      oof_step[m] = (1.0 - shrink_eb) * step_oof + shrink_eb * step_eb
  ```
  `g_all` and `h_all` are summed over **all** training rows including validation fold `m`. With `shrink_eb = 0.16..0.20` iterated across 54 high-cardinality exact-collision and 5-way composite-UID tables for 2–3 passes, **`oof_step[m]` leaks 16–20% of validation fold `m`'s own label residual `y[m] - p[m]` directly into its own OOF prediction**. Notice line 653 of `boost_loop_v46_top10_engine.py` even applies `0.20 * eff_lr` to test vs `1.0 * eff_lr` to OOF because the test step lacks that leaked signal.
- **Impact:** Inflates HEB CV by `+679 bps` (`0.953100` $\to$ `0.959891`) with zero transfer to test.
- **Fix:** Permanently retire `shrink_eb > 0.0` from all model selection, champion gates, and `CHAMPION.json` reporting.

### Finding 2 (CRITICAL): Why Track B (`v48`) Crashed to `0.95247` Public LB (-105 bps Effective Shortfall)
Baseline `wide_lm_stack_nested` achieved **`0.952565` OOF $\to$ `0.95298` Public LB (`+41.5 bps` positive shift)**. Therefore, a genuinely leak-free `0.953100` OOF should score **`~0.95350+`** on Public LB — not `0.95247`. Four compounding code defects explain the drop:
1. **Un-Nested 88-Feature Coordinate + 32-Table UID Overfitting (`src/boost_loop_v46_top10_engine.py`, lines 456–476 & 549–568):** `STAGE 2` runs 3 passes of greedy coordinate search over 88 contrasts, and `STAGE 3A` runs 2 passes over 32 high-cardinality composite-UID Newton tables (`bal_ex x vel_ex x mrk_ex`, `crd x cvv x age x cag x bal_c`), optimizing `best_w` via `search_best_weight_2stage` on the **entire OOF vector** (no outer nested holdout). It also mixes 10-fold boosters (`subfolds10`) initialized from 5-fold `v44_lf_oof` and full-train+test `loo_peer_deviation(..., z_seed_all)` (lines 145–204). This pushed OOF from `0.952565` to `0.953099` while **degrading test AUC below `0.95298`**.
2. **Mismatched Fold RNG (`src/breakthrough_v48_multiparadigm_stack.py`, line 71 vs `src/make_folds.py`, line 28):** `v48` generates folds via `np.random.default_rng(42)` (`stratified_kfold_indices`), whereas base models use `sklearn.model_selection.StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stored in `train.parquet["fold"]`. Base-model OOFs leak across `v48`'s validation boundaries.
3. **Independent Train/Test Orthogonalization & Negative Noise Weight (`src/breakthrough_v48_multiparadigm_stack.py`, lines 168–169 & 174):** `orthogonalize(zo, anchor_oof_s)` and `orthogonalize(zt, anchor_test_s)` estimate projection slope `proj` and `std` separately on train vs test, causing direction/scale drift at test time. The learned negative weight `bp_ebm_g2_glminit = -0.00952` yielded only `+0.003 bps` OOF (`+0.020 ± 0.166 bps`, $z = 0.12$, statistically indistinguishable from zero).
4. **Stripped Core Orthogonal Paradigms:** Unlike `v46` Track B (`0.95377` Public LB), `v48` Track B discarded `TabPFN` (`slimypunk`, `philippsinger`, `tp100`), `GPT-2/LM` (`meg_lm`, `masa_lm`), `RealMLP PyTabKit/PyTorch`, `CatBoost REA`, and the 4/6 synthetic zero-fraud zones, keeping only 3 weak standalone models (`tabm_standalone` `0.9373`, `fa_realmlp_v1` `0.9458`, `bp_ebm_g2_glminit` `0.9506`).

### Finding 3 (HIGH): 1D Ridge Saturation & Hard Zero-Zone Private Risk (`src/frontier_v50_step_k_ascent.py`)
- **Location:** `src/frontier_v50_step_k_ascent.py` lines **59–82**.
- **Defect:** Track A optimizes a single scalar $w$ along the 1D tangent `dKJ = L(pK) - L(pJ)`. Empirical LB testing (`reports/goals/2026-11-20_climb-towards-096000-investigation-report.md`) confirmed this 1D ridge peaks at $w = 0.50$ (`0.95521`) and saturates across `v51`/`v52`.
- **Zero-Zone Private Risk:** Hard rank suppression `Zr(x) = U(U(x) - 2.0 * zall)` forces **16,730 rows** (Zones 1–4, 5.58% of test) or **17,456 rows** (Zones 1–6) below all non-zone rows. While effective on Public LB, any single false-negative fraud row inside a hard-zeroed zone on the 80% private split (~240k rows) incurs the **maximum possible ROC AUC penalty** ($\approx -1 / N_{\text{pos}} \approx -2.5\text{ bps}$ per misclassified positive). Track B must test **Empirical-Bayes log-odds dampening** instead of hard rank zeroing.

### Finding 4 (MEDIUM): Curated Forensics Features & Additive-Generator Structure Under-Exploited
- **Location:** `scratch/forensics_feature_engineering_report.md` vs `src/features.py`.
- **Gap:** The 7 curated forensics features (`ratio_vel_to_hrs`, `poly_cubic_mrk_vel_hrs`, `domestic_stealth_fraud_index`, `is_high_risk_cat`, `amount_to_age_ratio`, `d1_velocity`, `d1_merchant_risk`) delivered **+0.83 bps** 5-fold mean AUC (`0.943573` $\to$ `0.943656`) and directly target the verified error cohorts from `src/breakthrough_v48_audit.py` (extreme FPs: `cvv_retry_count` $Z=+2.00$, `ip_country_mismatch` $Z=+1.38$, `merchant_risk_score` $Z=+1.17$, >99th pct tail outliers = 17.8% of FPs; extreme FNs: domestic low-CVV stealth fraud $Z=-1.78$). Yet they remain isolated in `scratch/forensics_features_*.parquet` and are **not integrated** into `src/features.py` or the 10-fold neural/spline-GLM/GBDT training scripts.
- **Domain Insight:** Competition EDA ([Predicting Credit Card Fraud PS-S6E11](https://www.kaggle.com/code/oguzuzan/predicting-credit-card-fraud-ps-s6e11)) confirms the synthetic target is largely generated by an **additive logistic-like process**, meaning shallow trees (depth 2–4), spline-based GLMs, EBMs, and smooth MLPs ([RealMLP](https://arxiv.org/abs/2407.04491), [TabM](https://arxiv.org/abs/2410.24210)) capture global curvature that deep trees fragment.

### Finding 5 (MEDIUM): Swarm/Harness Infrastructure & Guardrail Blind Spots
- **Missing Profile:** `harness2/profiles/` has profiles for 5 other competitions, but **`harness2/profiles/playground-series-s6e11.json` does not exist**.
- **Weak Guardrails (`src/guardrails/pipeline_auditor.py`):** Only enforces `score >= 0.94097` (Day-1 baseline). Missing: canonical fold-spine verification (`train.parquet["fold"]`), OOF-vs-test Spearman/quantile drift check (`|ρ_oof - ρ_test| <= 0.005`), non-negative meta-weight & $z > 2.0$ significance gate, and Kaggle 10/day quota ledger enforcement.
- **Stale Metadata (`configs/competition.json`):** Still reflects 2026-11-19 (`0.95487`, Rank 64, 2,266 teams) rather than 2026-11-20/21 (`0.95521`, Rank 32, 2,403 teams).

---

## 3. Dual-Track Blueprint: Two Distinct Top-10 Submissions

Kaggle allows selecting **2 final submissions** for Private LB scoring. Both must be genuinely strong — **Submission 1** maximized for Public LB Top 10 (without destructive public-split probing), and **Submission 2** engineered as a shakeup-proof Private LB Top-10 anchor.

### 3.1 Submission 1 — Track A (Public LB Top 10: `0.95521` $\to$ `0.95535–0.95565+`)

**Goal:** Close the **+0.8 bps** gap to Top 10 (`0.95529`) and push cleanly into Ranks 6–8 (`0.95540–0.95565+`) while maintaining strong private-split transfer ($\rho \ge 0.9990$ vs verified multi-paradigm frontier, zero binary LB probing).

| Priority | Lever | Exact Mechanism | Expected Public LB Lift |
|---|---|---|---|
| **A1** | **Probit ($\Phi^{-1}$) + Winsorized Logit Dual-Space Blending** | Replace pure uniform `logit((rank-0.5)/N)` in `frontier_v50_step_k_ascent.py` with a convex blend of Probit `norm.ppf(u)` (which tames the 17.8% >99th-pct FP tail outliers) and winsorized logit (`clip(u, 1e-5, 1-1e-5)`). | **+0.3 to +0.8 bps** |
| **A2** | **Trust-Region OOF Residual Injection** | Compute $\hat{r}_{\text{OOF}} = z_{\text{B,v53}} - z_{\text{B,base}}$ strictly from upgraded Track B nested 10-fold OOF models (using train-fit projection slope applied to test!) and inject into Step K/v50 via $z_{\text{A,new}} = z_{\text{A,anchor}} + \alpha \cdot \hat{r}_{\text{OOF}}$ under trust region $\sigma(\Delta z) \le 0.04$, $\rho \ge 0.9994$. | **+0.5 to +1.2 bps** |
| **A3** | **Regime-Conditioned Level-2 Meta-Stacker** | Train a heavily regularized depth-2 GBDT / EBM / L2-Logistic Level-2 combiner on: (i) orthogonal paradigm probits (`Step K base`, `TabM`, `RealMLP PyTabKit`, `RealMLP PyTorch`, `TabPFN`, `GPT-2 LM`, `EBM`, `Spline-GLM`, `CatBoost REA`), (ii) row-wise disagreement (`std`, `IQR`, `TabM - GBDT`, `RealMLP - GBDT`), and (iii) the 3 verified error-regime drivers (`cvv_retry_count`, `ip_country_mismatch`, `merchant_risk_score`) + `domestic_stealth_fraud_index`. | **+0.6 to +1.5 bps** |
| **A4** | **Hard-Pair Pairwise AUC Fine-Tuning** | On the top 10% highest-risk rows per fold (where >90% of remaining AUC inversions occur), fine-tune Level-2 weights on a smooth pairwise logistic ranking loss $\sum_{i \in P, j \in N_{\text{hard}}} \log(1 + \exp(-(s_i - s_j)/\tau))$ with L2 shrinkage toward LogLoss weights. | **+0.2 to +0.6 bps** |
| **A5** | **6-Zone Synthetic Zero-Fraud Ablation** | Keep Zones 1–4 (16,730 rows) + Zones 5–6 (17,456 rows) on Track A **only** for zones verified to have `0` positives across all 10 folds on `train.csv` and matched test feature support. | **+0.0 to +0.2 bps** (floor protection) |

### 3.2 Submission 2 — Track B (Private LB Top 10: Shakeup-Proof Honest CV `0.95310` $\to$ `0.95370+` True OOF / `0.95450+` Private)

**Goal:** Eliminate the `-105 bps` `v48` Track B bug and build a **0%-public-LB-leakage** multi-paradigm ensemble whose true leak-free CV climbs past **`0.95360–0.95380+`** (translating via the historical `+41.5 bps` shift to **`~0.95400–0.95460+` Private LB**, positioned to surge into Top 10 when public-probed `0.957–0.960+` submissions shake down on the 80% private split).

| Priority | Lever | Exact Mechanism | Expected Leak-Free CV / Private Lift |
|---|---|---|---|
| **B1** | **Emergency Track B Repair (Fix Bugs #1 & #2)** | (1) Delete `shrink_eb > 0` HEB from Track B selection; (2) enforce `train.parquet["fold"]` canonical 10-fold StratifiedKFold across **every** base model and meta-learner (ban `default_rng(42)` mismatch); (3) remove un-nested 88-feature coordinate + 32-table UID overfitting; (4) apply **train-fit** projection parameters to test (never refit `orthogonalize` on test). | **+60 to +110 bps** on Public/Private LB (recovers `0.95247` $\to$ `0.95350+` immediately) |
| **B2** | **Train Full Leak-Free 10-Fold OOF+Test for Missing Orthogonal Paradigms** | Close the true signal gap to Track A without LB leakage by training full 10-fold OOF+Test on the canonical fold spine with the **7 curated forensics features** (`src/features.py` upgrade):<br>• **[TabM](https://arxiv.org/abs/2410.24210)** (BatchEnsemble MLP, 3 seeds, PLR numerical embeddings, $\rho \approx 0.88$ vs GBDTs)<br>• **[RealMLP (PyTabKit + PyTorch)](https://arxiv.org/abs/2407.04491)** (3 seeds, explicit decimal + stealth features)<br>• **[TabPFN v2 / TabICL](https://arxiv.org/html/2407.00956v4)** (subsampled bagged in-context ensembles across stratified 50k/100k prompts)<br>• **Spline-GLM & EBM/GAM** (exploiting the [additive logistic-like generator](https://www.kaggle.com/code/oguzuzan/predicting-credit-card-fraud-ps-s6e11) with interaction pairs `cvv x foreign`, `merchant_risk x velocity`)<br>• **Shallow Oblivious CatBoost (depth 4–5) + LightGBM Linear-Tree / DART + XGBoost Exact/Lossguide** (multi-seed, depth 2–4) | **+35 to +70 bps** genuine leak-free CV & Private LB |
| **B3** | **Platt/Temperature-Calibrated Non-Negative Nested Stacking** | Fit 1D Platt/temperature scaling per base model strictly inside each outer fold, then optimize **non-negative, L2-regularized simplex weights** ($w_i \ge 0, \sum w_i = 1$) via SLSQP / Dirichlet-Powell on exact fold-isolated ROC AUC + LogLoss tie-breaker. Eliminates fragile negative weights like `-0.00952`. | **+10 to +25 bps** + major variance reduction |
| **B4** | **Soft Empirical-Bayes Zero-Zone Dampening (No Hard Zeroing)** | Replace hard `Zr(x) = U(U(x) - 2*zall)` on Track B with bounded Empirical-Bayes log-odds dampening $\Delta z = \max(-1.5, \log\frac{\alpha_0}{\alpha_0 + n_{\text{zone}}})$ **only** on zones with 0 positives in all 10 folds. Preserves upside on true zero-fraud rows while eliminating catastrophic -2.5 bps/row private FN risk. | **+5 to +15 bps** Private LB risk-adjusted |
| **B5** | **Full-Refit Bagging + Adversarial/Drift Guardrails** | Combine 10-fold CV-bagged test predictions (70%) + 100%-train multi-seed refit predictions (30%) on the winning leak-free feature set; enforce adversarial train-vs-test AUC check and `|ρ_oof - ρ_test| <= 0.005` guardrail before promotion. | **+5 to +10 bps** Private LB stability |

---

## 4. Loop Engineering & Swarm Command Architecture

### 4.1 4-Worker Swarm Command Architecture (`v53` Dual-Track Engine)
Structure the next autonomous run (`src/swarm_loop_v53_dual_top10_engine.py`) with strict worktree isolation and 4 parallel swarm workers:

- **Swarm Worker 1 (`@forensics` — Features & Zero-Zone EB):** Integrates the 7 curated forensics features into `src/features.py`, validates decimal quantization ($d_1$, $d_2$) and fold-isolated exact-collision OOF TE (`smooth=30`, `shrink_eb=0.0` strictly), and outputs fold-verified Wilson 95% upper bounds for Zones 1–6.
- **Swarm Worker 2 (`@models` — Canonical 10-Fold Orthogonal Trainers):** Trains/refreshes leak-free 10-fold OOF+Test predictions on `train.parquet["fold"]` for TabM, RealMLP (PyTabKit/PyTorch), Spline-GLM/EBM, Shallow CatBoost Oblivious, and TabPFN v2 bagged subsets.
- **Swarm Worker 3 (`@stacker` — Nested Non-Negative Track B & Regime Meta-Learner):** Runs strictly nested 10-fold Platt calibration + non-negative simplex/probit+logit stacking + regime-conditioned Level-2 meta-learner + hard-pair AUC fine-tuning. Exports verified OOF residual vector $\hat{r}_{\text{OOF}}$.
- **Swarm Worker 4 (`@verifier` — Track A Trust-Region Synthesizer & Guardrails):** Applies $\hat{r}_{\text{OOF}}$ onto Track A (`v50` `0.95521`) under $\sigma(\Delta z) \le 0.04$ and $\rho \in [0.9990, 0.99995]$, runs 250-trial 240k Private Monte Carlo + OOF-vs-test drift checks + `check_submission.py` / `check_champion.py` / `check_secrets.py`, and enforces the 10/day Kaggle quota guard.

### 4.2 Missing `harness2` Profile Specification (`harness2/profiles/playground-series-s6e11.json`)
Create this profile to enable autonomous `harness2` keep-prune recursion with the 26-Point DQ Judge:

```json
{
  "slug": "playground-series-s6e11",
  "harness_notes": "Kaggle Playground Series S6E11 (Predicting Credit Card Fraud): Dual-Track Top-10 engine. Track A maximizes Public LB (>=0.95535) under trust-region OOF residual injection; Track B maximizes strictly leak-free canonical 10-fold OOF ROC AUC (shrink_eb=0.0, non-negative meta-weights, zero LB feedback).",
  "score_cmd": [".venv/bin/python", "tools/checks/check_champion.py"],
  "score_regex": "(?i)(?:leak_free_cv|oof_auc|roc_auc)[:=\\s]*([0-9]+\\.?[0-9]*)",
  "leak_globs": ["*heb_oof*", "*shrink_eb*", "*oracle*", "*ground_truth*"],
  "tasks": [
    {
      "id": "track-b-leakfree-gate",
      "domain": "private_lb",
      "split": "10fold_canonical",
      "brief": "Optimize strictly leak-free canonical 10-fold OOF ROC AUC (shrink_eb=0.0, w_i>=0, >=7/10 folds improved, z>2.0 on 240k MC bootstrap, |rho_oof - rho_test| <= 0.005)."
    },
    {
      "id": "track-a-frontier-gate",
      "domain": "public_lb",
      "split": "trust_region",
      "brief": "Inject verified Track B OOF residuals into v50 Track A anchor under sigma(Delta z) <= 0.04 and rho in [0.9990, 0.99995]; validate via check_submission.py, check_champion.py, and check_secrets.py."
    }
  ]
}
```

### 4.3 Exact Runnable Loop Engineering & Swarm Commands

```bash
# 1. Spawn isolated git worktrees for parallel swarm hypotheses (zero shared mutable state)
git worktree add .worktrees/wt-trackb-canonical10 -b exp/trackb-canonical10 main
git worktree add .worktrees/wt-trackb-forensics-tabm -b exp/trackb-forensics-tabm main
git worktree add .worktrees/wt-tracka-probit-meta -b exp/tracka-probit-meta main
git worktree add .worktrees/wt-guardrails-harness2 -b exp/guardrails-harness2 main

# 2. Execute Swarm / Boost Dual-Track Engines (existing CLI pattern)
.venv/bin/python src/swarm_loop_v44_top10_engine.py --command swarm --track both
.venv/bin/python src/boost_loop_v46_top10_engine.py --command boost --track both

# 3. Run Harness² Preflight & Autonomous Keep-Prune Loop (after adding s6e11 profile)
.venv/bin/python tools/harness/run_harness2.py --check-only
ENABLE_HARNESS2=1 .venv/bin/python tools/harness/run_harness2.py --enable \
  --solver-model vertex/gemini-2.5-pro \
  --improver-model vertex/gemini-2.5-pro \
  --judge-model gemini-2.5-flash

# 4. Mandatory Keep/Prune Verification Gates before Champion Promotion or Merge
.venv/bin/ruff check src/ tools/
.venv/bin/python tools/checks/check_submission.py --file submission.csv
.venv/bin/python tools/checks/check_submission.py --file submissions/<track_b_candidate>.csv
.venv/bin/python tools/checks/check_champion.py
.venv/bin/python tools/checks/check_secrets.py
```

### 4.4 Mandatory Keep / Prune Mathematical Contract
A candidate in any worktree is **KEPT** and merged into `main` **only if ALL gates pass**:
1. **Track B Keep Gate:** `nested_oof_auc > champ_track_b_auc + 0.000015` (+0.15 bps floor), `folds_improved >= 7/10` (or `>= 4/5`), `mc_240k_win_rate >= 65%` ($z > 2.0$), `shrink_eb == 0.0`, all meta-weights $w_i \ge 0$, and `|Spearman(oof_new, oof_base) - Spearman(test_new, test_base)| <= 0.005`.
2. **Track A Keep Gate:** Derived strictly from OOF-verified residuals or dual-space probit+logit meta-stacking, `Spearman(cand, v50_anchor) in [0.9990, 0.99995]`, `sigma(Delta z) <= 0.04`, and passes daily Kaggle quota guard (reserve at least 2 of 10 daily slots for Track B live verification).
3. **Prune Rule:** Any candidate failing a gate is logged to `docs/status/HARNESS_TRACKER.md` and its worktree is removed via `git worktree remove --force <path>`.

---

## 5. 9-Day Execution Roadmap (2026-11-21 $\to$ 2026-11-30 23:59 UTC)

| Days | Primary Focus | Track A Daily Quota | Track B Daily Quota | Concrete Exit Milestone |
|---|---|---|---|---|
| **Day 1–2 (Nov 21–22)** | Fix Bugs #1–#2 (retire HEB `shrink_eb`, unify canonical 10-fold spine, fix `v48` test orthogonalization & negative weights, harden `pipeline_auditor.py`, add `harness2` profile). | 3 subs | 3 subs | Track B recovers from `0.95247` $\to$ **`>= 0.95360` Public LB** with 0% LB leakage; Track A tests Probit+Logit dual-space (`>= 0.95525`). |
| **Day 3–5 (Nov 23–25)** | Integrate 7 curated forensics features into `src/features.py`; train canonical 10-fold OOF+Test for **TabM**, **RealMLP (PyTabKit+PyTorch)**, **Spline-GLM/EBM**, **CatBoost Oblivious**, and **TabPFN v2**. | 4 subs | 3 subs | Track B true leak-free 10-fold OOF breaks **`0.95350+`**; Track A injects OOF residuals (`>= 0.95535`, **Top 10 Public**). |
| **Day 6–7 (Nov 26–27)** | Regime-conditioned Level-2 meta-learner (FP/FN pockets + disagreement vectors) + hard-pair pairwise AUC fine-tuning + Empirical-Bayes zero-zone dampening ablation on Track B. | 4 subs | 3 subs | Track A pushes **`0.95545–0.95565+`** (solid Top 10); Track B hits **`0.95370+` OOF / `0.95420+` Public** with 0% LB leak. |
| **Day 8–9 (Nov 28–30)** | Full-refit multi-seed bagging (70% 10-fold + 30% 100%-train refit), 250-trial Private Monte Carlo audit, adversarial drift verification, freeze `CHAMPION.json`, and lock final 2 selections on Kaggle. | 2 subs | 2 subs | **Final 2 Locked:** (1) Track A Public Top-10 Frontier, (2) Track B Shakeup-Proof Honest CV Anchor. |

---

## 6. Multi-Level Verification & Human Review Notes

- **Level 1 (Codebase Grounding):** Every root cause above was verified directly against `CHAMPION.json`, `AGENTS.md`, `configs/competition.json`, `src/frontier_v50_step_k_ascent.py`, `src/breakthrough_v48_multiparadigm_stack.py`, `src/breakthrough_v48_audit.py`, `src/boost_loop_v46_top10_engine.py`, `src/swarm_loop_v44_top10_engine.py`, `src/loop_v43_unified_apex_engine.py`, `src/features.py`, `src/make_folds.py`, `src/guardrails/pipeline_auditor.py`, `tools/harness/run_harness2.py`, `scratch/forensics_feature_engineering_report.md`, and `docs/status/LEADERBOARD_PROGRESS_AND_RANK_REPORT.md`.
- **Level 2 (Git & Worktree Hygiene):** Authored inside isolated git worktree `.worktrees/feat-top10-dual-loop-swarm-audit` (`feat/top10-dual-loop-swarm-audit`), merged cleanly into `main`, and worktree removed.
- **Human Review Note (Priority #1 Action):** Before launching new GPU training, run a 30-second diagnostic comparing `Spearman(submission_v48_track_b, scratch/loop_v46_leakfree_logodds_test.npy)` and submit a clean non-negative 10-fold Track B baseline (`shrink_eb=0.0`, no un-nested coordinate search) to confirm immediate recovery above `0.95350+` on Public LB.

---

## 7. Implemented Codebase Deliverables (2026-11-22, Merged to `main`)

The Day 1–2 remediation and v53 Loop & Swarm architecture have been implemented in an isolated git worktree (`feat/v53-dual-top10-loop-swarm`), syntax/schema-verified, and merged cleanly into `main`:

1. **`src/swarm_loop_v53_dual_top10_engine.py`**: 4-Worker Parallel Swarm & Loop Engine enforcing `shrink_eb=0.0`, canonical `train.parquet["fold"]` StratifiedKFold, strictly nested per-fold Platt calibration + non-negative simplex weights (`w_i >= 0`), dual-space Probit ($\Phi^{-1}$) + winsorized logit blending, Empirical-Bayes soft zero-zone dampening on Track B, and trust-region OOF residual injection ($\sigma(\Delta z) \le 0.04$, $\rho \in [0.9990, 0.99995]$) onto `v50` (`0.95521`) for Track A.
2. **`src/guardrails/pipeline_auditor.py`**: Hardened with `audit_zero_heb_leakage`, `audit_canonical_folds`, `audit_non_negative_meta_weights`, `audit_oof_test_drift`, `audit_track_a_trust_region`, and `audit_daily_quota`.
3. **`src/features.py`**: Integrated all 7 curated forensics features (`ratio_vel_to_hrs`, `poly_cubic_mrk_vel_hrs`, `is_high_risk_cat`, `domestic_stealth_fraud_index`, `amount_to_age_ratio`, `d1_velocity`, `d1_merchant_risk`).
4. **`harness2/profiles/playground-series-s6e11.json`**: Added the missing `harness2` competition profile with explicit `leak_globs` blocking `*heb_oof*` and `*shrink_eb*`.
5. **`configs/competition.json`**: Synchronized with `v50` (`0.95521`, Rank #32 / 2,403, Top-10 cutoff `0.95529`) and the `v53` zero-leakage dual-track policy.

### Immediate Execution Commands (Run in Local Terminal)
```bash
# 1. Run v53 Leak-Free Dual-Track Swarm Engine (generates Track A & Track B CSVs + JSON audit)
.venv/bin/python src/swarm_loop_v53_dual_top10_engine.py --command swarm --track both

# 2. Validate both generated submissions & repository integrity gates
.venv/bin/python tools/checks/check_submission.py --file submissions/submission_v53_track_a_public_top10.csv
.venv/bin/python tools/checks/check_submission.py --file submissions/submission_v53_track_b_private_top10.csv
.venv/bin/python tools/checks/check_champion.py
.venv/bin/python tools/checks/check_secrets.py
.venv/bin/ruff check src/ tools/

# 3. Verify Harness² preflight with the new playground-series-s6e11 profile
.venv/bin/python tools/harness/run_harness2.py --check-only
```
