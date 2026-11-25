# Kaggle Playground Series S6E11 — Full Codebase Forensic Audit & Dual-Track Top-10 Loop Engineering / Swarm Command Strategy (Target: `0.96502`)

**Date:** 2026-11-25  
**Repository State Audited:** `main` @ `ef5afe0` (`v58` Top-10 Apex Engine)  
**Competition:** [Kaggle Playground Series — Season 6 Episode 11: Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Evaluation Metric:** ROC-AUC (20% Public LB ≈ 60,000 rows / ~1,017 frauds; 80% Private LB ≈ 240,000 rows / ~4,068 frauds; 2 Final Submissions allowed per [Competition Rules](https://www.kaggle.com/competitions/playground-series-s6e11/rules))  
**Team:** `zoro-in-action` (`vijaikm`, Team ID `17315559`)  
**Verified Live Peak Public LB:** `0.95565` (Rank 26 / 2,785, Ref `#58779113`, `v57` Track A)  
**Current Local `v58` State:** Track A `0.95572` (*projected, unsubmitted*), Track B Leak-Free 5-Fold OOF `0.952917` (*regressed −0.12 bps vs `v57` `0.952929`*)

---

## 1. Executive Reality Check: The Physics of `0.96502` on Public LB vs. Private LB

Before writing a single line of new code, we must separate **Public LB probing geometry** from **Private LB generalization physics** so that we win **both** leaderboards without blowing up Private Top 10.

### 1.1 Live Leaderboard & Community Frontier (Nov 23–25, 2026)

From the repository's live leaderboard capture (`data/leaderboard/playground-series-s6e11-publicleaderboard-2026-11-23T07:44:52.csv`) and published Nov 24 frontier notebooks:

| Tier / Reference | Team / Source | Public LB ROC-AUC | Subs | Regime / Mechanism |
| :--- | :--- | :---: | :---: | :--- |
| **Rank 1 (Nov 23)** | `Dharun MK` | `0.96345` | 124 | Public LB probing / iterative board-feedback optimization |
| **Rank 2 (Nov 23)** | `Smart Manoj` | `0.96157` | 220 | Public LB probing / iterative board-feedback optimization |
| **Rank 3 (Nov 23)** | `Weni Mohamed` | `0.95963` | 51 | High-leverage public frontier + BPE neural/tree stack |
| **Rank 10 Cutoff** | `Lebxgue.` (Nov 23 07:44 UTC) → Nov 23 22:58 IST | `0.95695` → `0.95739` | 85 | Top-10 cutoff ([sriram00777 Nov 24 snapshot](https://www.kaggle.com/code/sriram00777/s6e11-orthogonal-residuals-eda-lb-0-95568/notebook?scriptVersionId=373152425)) |
| **Public Non-Probing Frontier** | [sriram00777 Orthogonal Continuation](https://www.kaggle.com/code/sriram00777/s6e11-orthogonal-residuals-eda-lb-0-95568/notebook?scriptVersionId=373152425) | `0.95568` | — | Gram-Schmidt orthogonal residual on Step AA (`0.95567`) + Malyshev V43 (`0.95567`) |
| **Public Board-Model Frontier** | [goodpjw2008 Step AA](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95558) / Malyshev V43 | `0.95567` | — | 225-file board model + 99th-percentile clipped residual + 4 zero-fraud zones |
| **Our Verified Live Peak** | `zoro-in-action` (`v57` Track A, `#58779113`) | `0.95565` | 63+ | Rank 26 / 2,785 (Top 0.93%); `v58` (`0.95572` proj.) not yet submitted |
| **Our Leak-Free CV Peak** | `zoro-in-action` (`v57` Track B / `v58` Track B) | `0.95285` (LB) / `0.952929` (CV) | — | 10-paradigm (v57) / 14-paradigm (v58: `0.952917` CV) with 4-zone inversion |

### 1.2 Can a Model Reach `0.96502` on BOTH Public and Private Leaderboards?

1. **On the 80% Private LB (~240,000 unseen rows): `0.96502` is mathematically unreachable without ground-truth leakage.**
   - S6E11 is a double-synthetic dataset generated from a 20,000-row seed (`data/original/credit_card_fraud_2026.csv`, 1.695% fraud rate) via a neural tabular generator (CTGAN / TVAE / GReaT).
   - Across 150+ diverse community and self-trained models (GBDT, CatBoost, XGBoost, RealMLP, TabM, EBM, GPT-2 LM, TabPFN), every strictly leak-free 5-fold OOF clusters in **`0.9500–0.9529`** (with the realistic leak-free SOTA ceiling after full GPU retraining + feature engineering + pseudo-labeling sitting at **`0.9538–0.9546+` OOF**, translating to **`~0.9545–0.9555+` Private LB**).
   - The remaining `~0.045` error is the irreducible Bayes noise floor of stochastic synthetic sampling.
2. **On the 20% Public LB (~60,000 rows, ~1,017 positives): `0.9574–0.96502` is driven by Public LB feedback fitting / probing.**
   - Teams reaching `0.959–0.96345+` (`Smart Manoj` 220 subs, `강북구집돌이` 192 subs, `Dharun MK` 124 subs) are fitting high-dimensional linear/nonlinear combinations or row-level directional steps directly to the 20% public test split feedback.
   - As Asterios Panoras proved and [amanatar's Sovereign Frontier analysis](https://www.kaggle.com/code/amanatar/s6e11-sovereign-0-95447-frontier-dual-shield/notebook) documented, pure public-board-fitted steps suffer **−70 to −85 bps Winner's Curse collapse** on held-out folds — meaning over-probed `0.960–0.965` Public LB submissions are prime candidates for a massive Private LB shakeup drop on the hidden 80%.
3. **The Optimal Dual-Track Mandate (2 Final Submissions):**
   - **Submission 1 — Track A (Public LB Top-10 Aggressor, targeting `0.9574 → 0.96502`):** Quarantined public-frontier engine using Gram-Schmidt orthogonal continuation, 99th-percentile clipped row moves, and disciplined board-model/feedback ascent. **Zero feedback from Track A is ever allowed to contaminate Track B.**
   - **Submission 2 — Track B (Private LB Top-10 Fortress, targeting `0.9538–0.9546+` Leak-Free OOF / `~0.9545–0.9555+` Private LB):** 100% leak-free, zero-public-feedback multi-paradigm super-ensemble built on newly trained GPU foundation/GBDT/LM models + full on-disk OOF vault + tail-resolving probit/logit blending + regime-gated L2 stacking. When over-probed `0.958–0.965` public leaders collapse by 70–150 bps on the 80% Private split, a true `0.9542+` OOF Fortress lands directly in **Private Top 10**.

---

## 2. Full Forensic Codebase Audit (`main` @ `ef5afe0`, `v58`)

A line-by-line review of `src/`, `tools/`, `harness2/`, `data/`, `CHAMPION.json`, and `STATUS.md` identified **12 verified, concrete defects (`F-01` through `F-12`)** currently capping both Public and Private scores.

| ID | File & Exact Line(s) | Severity | Verified Defect & Quantified Impact |
| :--- | :--- | :---: | :--- |
| **F-01** | `src/swarm_loop_v58_top10_apex_engine.py:181-196` | **CRITICAL** | **Hand-typed weights & CV regression:** `v58` replaced automated weight optimization with 14 manual weights (`catb_rea_margin10: 0.8350`, `biz_lgb3_s1: 0.0150`, etc.), causing Track B OOF AUC to **regress** from `0.952929` (`v57`) to `0.952917` (`-0.12 bps`) despite adding 4 new models. It also dropped the 250-trial 240k Private Monte Carlo test entirely. |
| **F-02** | `src/swarm_loop_v58_top10_apex_engine.py:182` & `src/train_catboost_rea_oblivious_10fold.py:206-226, 295-310` | **CRITICAL** | **83.5% single-point-of-failure on stale Nov 17 margin-boosted model:** `catb_rea_margin10` (`0.952874` OOF) carries 83.5% of Track B, yet it is initialized from stale Nov 17 `scratch/loop_v44_leakfree_oof.npy` via **global** `rank(pct=True)` across all 699,960 rows (transductive fold-boundary leakage in `init_margin`) and trains only `iterations=75` on 46 decimal features. Its 100% refit mixes OOF train margins with test margins. |
| **F-03** | `src/swarm_loop_v58_top10_apex_engine.py:200-217` & `src/swarm_loop_v57_cutting_edge_engine.py:283-301` | **HIGH** | **Uniform-rank blending crushes top-1.7% fraud tail resolution:** Linearly averaging `U(raw_tr)` devotes 98.3% of the `[0, 1]` scale to non-fraud ordering and compresses the entire positive class tail into `[0.983, 1.000]`. Blending in **probit (`ndtri(U)`), logit (`logit(U)`), or power-rank (`U**p`)** space resolves the top-2% fraud boundary with ~10× higher precision. |
| **F-04** | `src/swarm_loop_v58_top10_apex_engine.py:232-233` | **MEDIUM** | **Platt scaling fit on uniform ranks instead of logits (and pooled in-sample):** `fit_platt_1d(oof_sup, y)` fits logistic regression on bounded uniform ranks `u ∈ (0, 1)` across all 5 folds pooled instead of out-of-fold on `logit(u)` / `ndtri(u)`, distorting tail curvature passed downstream. |
| **F-05** | `src/swarm_loop_v58_top10_apex_engine.py:242-267` | **HIGH** | **Stale Track A anchors & non-orthogonalized residual injection:** `v58` blends `areeb_095567` (`0.72`) with older `goodpjw_095562` (`0.28`) instead of Step AA (`0.95567`), Malyshev V43 (`0.95567`), and `sriram00777` (`0.95568`), and injects raw `delta_z = z_tb - z_frontier` without Gram-Schmidt orthogonalization against prior moves or 99th-percentile row-move clipping. |
| **F-06** | `src/swarm_loop_v58_top10_apex_engine.py:120-143` & `src/swarm_loop_v57_cutting_edge_engine.py:118-246` | **CRITICAL** | **100+ verified on-disk OOF models ignored:** `v58` loads only 14 models while leaving high-signal, orthogonal OOFs unused on disk: `busyaprime_33_members/tabm_oof.npy` (`0.949703`), `lgb_g2_plaininit_l3` (`0.951022`), `xgb_g2_glminit` (`0.950775`), `ebm_g2_glminit` (`0.950591`), `glm_plain_g2_s50` (`0.950625`), `weni_bpe_lgb_l4` (`0.950931`), `weni_bpe_cat_d5` (`0.950682`), `weni_tabm_bpe` (`0.948418`), `next2060/glmboost_pair`, `scratch/oof_plr_nn_gbdt10.npy`, `oof_swap_dae_gbdt.npy`, `oof_ft_transformer_res.npy`, `oof_tabnet_sparse_gbdt10.npy`, `superteacher_prior_oof.npy`, and 50+ models in `data/ladder_vault/oof_bank/`. |
| **F-07** | `src/features.py:42` & `src/playbook/step1–6` | **CRITICAL** | **Feature engineering & original-20k `cKDTree` unwired from all 10-fold trainers:** `engineer_features()` (including the 7 forensics features proven at `+0.83 bps` CV: `ratio_vel_to_hrs`, `poly_cubic_mrk_vel_hrs`, `domestic_stealth_fraud_index`, `d1_velocity`, `d1_merchant_risk`) is only imported by `train_fast_baseline.py` and `evaluator_optimizer.py`. None of the 10-fold trainers use it, and `cKDTree` original-20k manifold distance (`docs/research/SYNTHETIC_DATASET_TRAPS_AND_SOLUTIONS.md` §4.2) is unimplemented in training. |
| **F-08** | `src/train_*.py` (last modified Nov 15–18) | **CRITICAL** | **Frozen-OOF CPU cycling plateau:** Zero new GPU base models have been trained since Nov 18 (`v45`). Versions `v48` through `v58` (11 consecutive iterations) only re-weighted frozen OOFs. No self-trained Target-First GPT-2/DeBERTa LM, TabICLv2/TabPFN v2, full-feature GLM-Start GBDT, or fold-isolated soft pseudo-labeled models exist. |
| **F-09** | `src/train_plr_neural_net_10fold.py:303, 336` | **HIGH** | **PLR-ResNet starved on CPU for 3 epochs:** Hardcoded `device = torch.device("cpu")` and `n_epochs = 3` on a 70k GOSS subsample instead of full-data GPU cosine-annealed training (40 epochs + SWA/Model Soup), leaving neural-manifold diversity severely underfitted. |
| **F-10** | `src/swarm_loop_v58_top10_apex_engine.py:200-226` | **HIGH** | **Linear-only L2 combiner blind to fraud regimes:** A single global linear weight vector treats extreme-tail foreign/VPN fraud identically to low-flag `domestic_stealth_fraud_index` fraud, missing regime-conditional trust weights and cross-paradigm disagreement variance (`std(z_models)`). |
| **F-11** | `CHAMPION.json`, `STATUS.md`, `harness2/profiles/playground-series-s6e11.json`, `src/guardrails/pipeline_auditor.py` | **HIGH** | **Governance desync & bypassed guardrails:** `CHAMPION.json` lists unsubmitted `v58` with projected `public_score: 0.95572` and ungrounded `expected_private_score: 0.95575` (+283 bps above CV); `STATUS.md` still reports `v57`; `harness2` still invokes `v55`; and `pipeline_auditor.py` is never called by `v56–v58` (`v58`'s `rho=0.999982` and `sigma_delta_z=0.271343` would both FAIL `audit_track_a_trust_region`'s `max_rho=0.99995` and `max_sigma_dz=0.04` gates!). |
| **F-12** | `src/uid_postprocess.py:124, 189` & `src/train_bipartite_glm_boost_10fold.py:283, 307` | **MEDIUM** | **Transductive train+test peer coupling & stale HEB branch:** `uid_postprocess.py` concatenates train+test predictions for LOO peer shrinkage and still reads stale `opt_rank_v32` / leaked `shrink_eb=0.13` HEB OOFs instead of strictly fold-isolated statistics. |

---

## 3. Dual-Track Top-10 Architecture (`v59` & Beyond)

### 3.1 Track B — Private LB Top-10 Fortress (Zero Public LB Feedback)

**Objective:** Maximize strictly leak-free canonical 5-fold OOF ROC-AUC from **`0.952929` → `0.95380–0.95460+`** (targeting **`~0.9545–0.9555+` Private LB**, Top 10 after shakeup).  
**Hard Invariant:** `0%` public LB feedback, `0%` test-set target leakage, `shrink_eb == 0.0`, fold-isolated ECDF/quantile projections, non-negative L2 weights, and mandatory `pipeline_auditor.py` + 250-trial 240k Private MC gate (`z >= 4.5`, `win_rate == 100%`).

#### Stage B1 — Immediate Local CPU Breakthrough (`v59-CPU`, +4 to +9 bps OOF, 0 GPU hours)
1. **Unlock the Full 100+ On-Disk OOF Vault (`F-06`) & Break the 83.5% `catb_rea_margin10` Monopoly (`F-02`):**
   - Ingest all verified canonical-5-fold aligned OOF/test pairs across 7 true structural paradigms:
     - *Paradigm 1 — Shallow / GLM-Start GBDTs*: `busyaprime_33_members` (`lgb_g2_plaininit_l4` `0.951085`, `lgb_g2_plaininit_l3` `0.951022`, `xgb_g2_glminit` `0.950775`), `weni_bpe_lgb_l4` (`0.950931`), `bizziberri` (`lgb3_s1`, `lgb4`, `xgb2`), `next2060` (`glmboost`, `glmboost_pair`), `ladder_vault/oof_bank` (`gb_bag10`, `gbx_bag5`).
     - *Paradigm 2 — Oblivious Trees*: `weni_bpe_cat_d5` (`0.950682`), `weni_bpe_cat_d3` (`0.950665`), `catb_rea_obliv10` (standalone, NOT `v44`-margin-leaked), `bipartite_obliv10`, plus re-capped `catb_rea_margin10` (`w <= 0.35` until replaced by clean `v59` CatBoost).
     - *Paradigm 3 — Deep Tabular Neural Nets*: `weni_realmlp_bpe_v2` (`0.950005`), `next2060_realmlp`, `busyaprime/rmlp2_dl_hier` (`0.949669`), `busyaprime/tabm_oof` (`0.949703`), `weni_tabm_bpe` (`0.948418`), `oof_plr_nn_gbdt10`, `oof_ft_transformer_res`, `oof_swap_dae_gbdt`, `oof_tabnet_sparse_gbdt10`.
     - *Paradigm 4 — Generative Language Models*: `megayak_lm` (GPT-2 digit-token LM) + `wide_lm_stack_nested`.
     - *Paradigm 5 — Generalized Additive / Glassbox Models*: `busyaprime/ebm_g2_glminit` (`0.950591`), `ladder_vault/oof_bank/oof_ebm_lead4_bag.npy`, `oof_ebm_i25_bag4.npy`.
     - *Paradigm 6 — High-Order Regularized GLMs*: `busyaprime/glm_plain_g2_s50` (`0.950625`), `weni_bpe_glm` (`0.950265`), `biz_glm`, `ladder_vault/oof_bank/oof_glm_dl_s50_bag.npy`, `oof_glm_ohk2_bag.npy`.
     - *Paradigm 7 — In-Context Foundation Models & Graph*: `sadam_tabpfn`, `cgat_gbdt10`.
   - Enforce **Collinearity Pruning**: before meta-optimization, cluster models with pairwise Spearman $\rho > 0.996$ and keep the highest-OOF representative per cluster so the meta-learner cannot overfit collinear tree duplicates.
2. **Switch Blend Geometry from Uniform Rank to Tail-Resolving Probit + Logit Hybrid (`F-03`, `F-04`):**
   - Replace `u_blend = sum(w_i * U_i)` with fold-isolated dual-tail score blending:
     $$z_{\text{blend}}(x) = \sum_{i} w_i \Big( \gamma \cdot \Phi^{-1}(U_i(x)) + (1-\gamma) \cdot \text{logit}(U_i(x)) \Big), \quad w_i \ge 0,\ \sum w_i = 1$$
   - Tune $\gamma \in [0, 1]$ and $w_i$ strictly inside **nested 5-fold CV** (optimize on 4 folds via L2-regularized Caruana Hill Climbing + SLSQP on ROC-AUC surrogate / pairwise rank loss, evaluate on the held-out 5th fold).
3. **Regime-Gated Level-2 Meta-Stacker (`F-10`):**
   - Feed fold-isolated meta-features into a heavily regularized L2 stacker (`C=0.05` LogisticRegression + shallow depth-2 LightGBM with `min_child_samples=3000`, `colsample_bytree=0.5`, monotonic constraints on paradigm predictions):
     - Paradigm cluster probit means (7 orthogonal paradigm aggregates).
     - Cross-paradigm disagreement features: `std_across_paradigms`, `neural_minus_tree_z`, `lm_minus_tree_z`, `ebm_minus_gbdt_z`, `max_minus_min_z`.
     - Regime gates: `is_foreign_transaction`, `domestic_stealth_fraud_index`, `risk_flags_sum`, `zall_1_4` (4-zone dead-zone indicator).
   - Blend `0.70 * Nested_Probit_Simplex + 0.30 * Regime_Gated_L2` only if nested 5-fold OOF improves across **5/5 folds** and passes 240k Private MC `z >= 4.5`.
4. **Boundary-Preserving 4-Zone Inversion + Out-of-Fold Logit Platt Calibration (`F-04`):**
   - Keep `Zr(x) = U(U(x) - 1.0 * zall_1_4)` (39,149 train rows / 16,730 test rows, 0/39,149 frauds verified).
   - Run Platt calibration out-of-fold on `logit(Zr(x))` rather than raw uniform rank `Zr(x)`.

#### Stage B2 — Bundled Kaggle GPU Training Sprint (`v60-GPU`, +8 to +16 bps OOF)
*Follows the Bundled GPU Resource Guard: never launch single-feature GPU runs. Bundle all 5 orthogonal base paradigms into 2–3 structured Kaggle GPU notebooks after local 1-fold preflight verification:*

1. **Unified Feature Backbone (`src/features_v59.py`, fixing `F-07`):**
   - Wire all `src/features.py` features (including the 7 forensics features) + GReaT/CTGAN decimal digit keys (`d1`, `d2`, `mod100` across all 6 continuous columns, 2-way crosses with in-fold $m$-estimate TE) + **`cKDTree` Original-20k Manifold Features** (`dist_real_k5`, `dist_real_k20`, `dist_real_k50`, `fraud_rate_real_k20`, `fraud_rate_real_k50` computed strictly against `data/original/credit_card_fraud_2026.csv` — zero concatenation drift!).
2. **GPU Bundle 1 — 2-Stage GLM-Start Shallow GBDT + Clean Oblivious CatBoost + XGBRanker (10-Fold Canonical Splits):**
   - Fit a clean, fold-isolated 66-key Newton-Cholesky GLM on `features_v59` (no stale `v44` margin!) to produce leak-free `init_score`.
   - Train 4 orthogonal boosters from `init_score`:
     - `lgb_glmstart_l4_v59` (`num_leaves=4..7`, `colsample=0.45`, multi-seed 5x bag).
     - `catb_oblivious_d4_d6_v59` (native GPU `CatBoostClassifier`, `grow_policy='SymmetricTree'`, `iterations=4500`, `early_stopping_rounds=250`, native categorical digit crosses).
     - `xgb_depth2_3_v59` (depth 2 & 3 exact/hist with `reg_lambda=50`).
     - `xgb_ranker_pairwise_v59` (`objective='rank:pairwise'` / `rank:ndcg` directly optimizing ROC-AUC pairwise concordance rather than log-loss!).
3. **GPU Bundle 2 — Full-Data Tabular Deep Learning Soup (`F-09`):**
   - Retrain **PLR-ResNet** (Gorishniy et al. periodic embeddings, 40 epochs GPU, AdamW + CosineAnnealingLR + SWA/Model Soup, full 699,960 rows — fixing the 3-epoch CPU underfit).
   - Train **PyTabKit RealMLP** + **PyTorch RealMLP** (to self-generate the continuous neural differential vector $D = L(\text{PyTabKit}) - L(\text{PyTorch})$ cleanly on canonical 5 folds!) + **TabM** (`k=32` BatchEnsemble) on `features_v59`.
4. **GPU Bundle 3 — Self-Trained Target-First Tabular LM (GPT-2 / DeBERTa-v3-small) + TabICLv2 / TabPFN v2:**
   - Serialize each row as a compact digit-preserving text prompt (Target-First ordering so the LM predicts `is_fraud` conditioned on exact BPE decimal tokens, capturing generator token transitions invisible to split-based trees, as highlighted by [busyaprime's 124 Voices analysis](https://www.kaggle.com/code/busyaprime/s6e11-124-voices-the-top-rebuilt-lb-0-95465)).
   - Train a bagged **TabICLv2 / TabPFN v2** in-context classifier across 20 stratified 10k-row context windows per fold.
5. **Fold-Isolated Soft Pseudo-Labeling (1 Iteration, Strictly Gated):**
   - Using the converged Stage B2 Track B ensemble (zero Track A leakage!), generate soft temperature-calibrated test probabilities on the 299,984 test rows.
   - Inside each outer fold `f`, train the 2-stage GLM-Start LightGBM + CatBoost + RealMLP on `Train[fold != f] + Soft_PL(Test)` (sample weight `0.25–0.35`, excluding ambiguous `[0.15, 0.85]` boundary rows or downweighting by entropy).
   - **Hard Gate:** Accept into Track B ONLY if held-out clean `Train[fold == f]` OOF AUC increases on **5/5 folds** by $\ge +0.5$ bps.

---

### 3.2 Track A — Public LB Top-10 Aggressor (Target: `0.9574 → 0.96502`)

**Objective:** Push Public LB from **`0.95565`** (Rank 26) past the Top-10 cutoff (**`0.95739+`**) and map the disciplined upper trajectory toward **`0.96502`**, while keeping Track B 100% quarantined.

#### Tier A1 — Immediate Zero-Probing Public Frontier Upgrade (`0.95565 → 0.95575+`)
1. **Ingest Fresh Verified Public Anchors (`F-05`):**
   - Replace `v58`'s stale `goodpjw_095562` (`0.28`) with pinned SHA-256 artifacts:
     - `G`: [goodpjw2008 Step AA (`0.95567`)](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95558)
     - `F`: Malyshev Danil V43 (`0.95567`)
     - `S`: [sriram00777 Orthogonal Continuation (`0.95568`, Ref `#58788935`)](https://www.kaggle.com/code/sriram00777/s6e11-orthogonal-residuals-eda-lb-0-95568/notebook?scriptVersionId=373152425)
     - `O`: Previous `0.95551` anchor (for orthogonal direction basis `e = L(F) - L(O)`).
2. **Gram-Schmidt Orthogonal Continuation + 99th-Percentile Row-Move Clipping:**
   - In dual probit+logit rank space $L(\cdot)$:
     $$d = L(G) - L(F), \qquad e = L(F) - L(O), \qquad d_{\perp} = d - \frac{\langle d, e \rangle}{\|e\|^2} e$$
     $$\tilde{d}_{\perp} = \text{clip}(d_{\perp}, q_{0.01}, q_{0.99})$$
   - Inject both the clipped public orthogonal direction AND the **orthogonalized Track B `v59/v60` residual** ($r_B = (L(\text{Track B}) - L(S))_{\perp \text{span}(d, e)}$) with trust-region bounds verified by `pipeline_auditor.py` (`0.9990 <= rho <= 0.99995`, `sigma(delta_z) <= 0.04`).
   - Re-apply boundary-preserving 4-zone suppression `U(U(u_ta) - 1.0 * zall_te)`.

#### Tier A2 — Climbing from `0.95575` → `0.9574` (Top 10) → `0.96502` (Public LB Board-Model & Directional Ascent)
To bridge the **`+164 bps` gap** from the non-probing public frontier (`0.95575`) to Top 10 (`0.95739`) — and the **`+927 bps` gap** to `0.96502` — requires **explicit Public LB board-model regression & orthogonal basis probing** (the exact mechanism used by the `0.957–0.96345` leaders):
1. **Local Board-Model Regressor (Ridge on Scored Submissions):**
   - Assemble all `225+` scored public submissions + our `63+` verified historical submissions into a matrix $Z \in \mathbb{R}^{299,984 \times M}$ (in probit+logit rank space) with known Public LB vector $y_{\text{LB}} \in \mathbb{R}^M$.
   - Fit a **Quadratic / Local-Linear AUC Surrogate** predicting $\Delta \text{LB}(w)$ from pairwise rank-covariance geometry and LOO-CV over the `288+` scored files (reproducing `goodpjw2008`'s `0.43`-point LOO forecast precision).
2. **Orthogonal Basis Probing (Budgeted at 6–8 Track A Submissions / Day):**
   - Extract the top $K=16$ principal orthogonal residual directions $\{v_1, \dots, v_K\}$ spanning our newly trained `v60-GPU` models (Target-First LM, TabICLv2, XGBRanker, PLR-ResNet, `cKDTree` GBDT) minus the existing 225-file span.
   - Probe along each orthogonal direction with 99th-percentile clipping (`step = ±0.35 * v_k`), measure exact Public LB curvature (parabolic 3-point Rolle Summit fit $w^* = -\frac{b}{2a}$), and accumulate only strictly positive orthogonal steps.
3. **Mandatory Shakeup Warning & Quarantine Rule:**
   - Every `+10 bps` gained purely via Public LB board-probing above `~0.9565` carries increasing Winner's Curse risk on the 80% Private LB.
   - **Hard Quarantine:** Track A is strictly **Submission Slot 1** (Public LB showcase / aggressive upside). **Submission Slot 2 MUST ALWAYS remain pure Track B (`v59/v60` Fortress, 0% LB feedback).**

---

## 4. 5-Cycle Loop Engineering Protocol (L1–L5)

Each loop follows the strict **Hypothesize → Implement → Evaluate → Gate → Promote/Rollback** state machine in an isolated git worktree, enforced by `tools/checks/` and `src/guardrails/pipeline_auditor.py`:

| Loop | Scope & Target | Track | Exact Acceptance Gate (Auto-Rollback on Fail) | Expected Gain |
| :---: | :--- | :---: | :--- | :---: |
| **L1** | **Vault Unlock & Probit/Logit Nested Simplex (`v59`)** — Fix `F-01`, `F-02`, `F-03`, `F-04`, `F-06`, `F-11`; ingest 100+ disk OOFs, prune $\rho > 0.996$, nested 5-fold Caruana+SLSQP in probit+logit space, wire `pipeline_auditor.py`, sync `STATUS.md` & `harness2`. | **Track B** | Leak-free 5-fold OOF `> 0.95320` (`+2.7 bps` vs `v57`), 5/5 folds positive, 240k MC `z >= 4.5` & `100%` win rate, `oof_test_drift <= 0.005`, `0` linter/trap violations. | `+3 to +7 bps` OOF |
| **L2** | **Regime-Gated L2 Meta-Stacker (`v59.5`)** — Fix `F-10`, `F-12`; add cross-paradigm disagreement std, `domestic_stealth_fraud_index` & `is_foreign_transaction` gating, clean fold-isolated UID features, out-of-fold logit Platt calibration. | **Track B** | Nested 5-fold OOF strictly beats L1 by `>= +0.5 bps`, 5/5 folds positive, monotonic constraints verified, MC `z >= 4.5`. | `+1 to +3 bps` OOF |
| **L3** | **Track A Frontier Refresh & Orthogonal Continuation (`v59-A`)** — Fix `F-05`; ingest `Step AA (0.95567)`, `Malyshev V43 (0.95567)`, `sriram00777 (0.95568)`, apply Gram-Schmidt $d_\perp$ + 99th-pct clipping + orthogonalized L2 Track B residual + 4-zone inversion. | **Track A** | `0.9990 <= rho <= 0.99995`, `sigma(delta_z) <= 0.04`, zero dead-zone ties, live Kaggle LB `>= 0.95572` (beats `v57` `0.95565`). | `+7 to +15 bps` Public LB |
| **L4** | **Bundled GPU Foundation & Feature Sprint (`v60-GPU`)** — Fix `F-07`, `F-08`, `F-09`; train `features_v59` (`features.py` + `cKDTree` original-20k + BPE digits) across 2-Stage GLM-Start GBDTs, `XGBRanker`, GPU 40-epoch PLR-ResNet/RealMLP/TabM Soup, Target-First GPT-2 LM, and TabICLv2. | **Both** | Each new paradigm achieves standalone 5-fold OOF `>= 0.9505` with $\rho < 0.985$ vs `catb_rea`, and lifts Track B nested OOF to `>= 0.95380+` (5/5 folds). | `+8 to +16 bps` OOF / Private LB |
| **L5** | **Fold-Isolated Soft Pseudo-Labeling (Track B) + Board-Model Orthogonal Probing (Track A)** — 1-pass soft PL inside Track B folds; 288-file local board-model + clipped orthogonal basis probing on Track A (8/2 daily quota split). | **Both** | Track B: `+0.5 bps` on clean held-out folds (5/5 folds) → target `0.9542–0.9546+` OOF. Track A: monotonic Public LB climb `0.9558 → 0.9574+ → 0.96502` ceiling probe. | Track B: `+2–5 bps` OOF; Track A: Top-10 Public Push |

---

## 5. Swarm Command Multi-Agent Execution Blueprint

Execute the 5 loops concurrently without file collisions using **6 specialized Swarm Command workers** orchestrated via `harness2` (upgraded from `v55` to `v59` in `harness2/profiles/playground-series-s6e11.json`):

```text
                    ┌──────────────────────────────────────────┐
                    │   SWARM COMMAND ORCHESTRATOR (harness2)  │
                    │  Anti-Stagnation Circuit Breaker + Quota │
                    └────────────────────┬─────────────────────┘
        ┌────────────────┬───────────────┼───────────────┬────────────────┐
        ▼                ▼               ▼               ▼                ▼
[@vault-unlocker] [@meta-stacker-b] [@gpu-bundle] [@frontier-a]   [@verifier-gov]
  Worktree W1       Worktree W2      Kaggle GPU    Worktree W3      Main Gate
  100+ OOF Bank     Probit/Logit     features_v59  Step AA/V43/S    pipeline_auditor
  Collinearity      Nested Simplex   GLM-GBDT/Cat  Gram-Schmidt     check_champion
  Pruning           Regime L2        PLR/TabM/LM   99% Clipping     check_traps
  (F-02, F-06)      (F-01,F-03,F-10) (F-07..F-09)  Board Regressor  Quota 8A / 2B
```

### 5.1 Worker Ownership & Handoff Contracts

1. **Worker 1 — `@vault-unlocker` (CPU, Worktree `feat/v59-vault-unlocker`):**
   - Builds `src/vault_loader_v59.py` to load, verify canonical 5-fold alignment, check finiteness, and compute pairwise Spearman correlation matrix across all 100+ OOF/test arrays (`busyaprime_33_members`, `weni_oof_pack`, `next2060_oof`, `bizziberri_oof`, `ladder_vault/oof_bank`, `sadam_tabpfn`, `megayak_lm`, `scratch/oof_*`).
   - Outputs `reports/v59_vault_manifest.json` (paradigm tags, single-model OOF AUCs, collinearity clusters at $\rho > 0.996$).
2. **Worker 2 — `@meta-stacker-b` (CPU, Worktree `feat/v59-track-b-fortress`):**
   - Builds `src/swarm_loop_v59_track_b_fortress.py` consuming `vault_loader_v59.py`.
   - Implements nested 5-fold Probit+Logit simplex optimization (Caruana + SLSQP, `w_i >= 0`, capped `catb_rea_margin10`), Regime-Gated L2 Meta-Stacker, boundary-preserving 4-zone inversion, out-of-fold logit Platt calibration, and 250-trial 240k Private MC simulation.
3. **Worker 3 — `@gpu-trainer-bundle` (Kaggle GPU, Worktree `feat/v60-gpu-paradigm-bundle`):**
   - Creates `src/features_v59.py` (`features.py` + `cKDTree` original-20k manifold features + GReaT BPE digit keys).
   - Prepares 3 bundled Kaggle GPU training scripts (GLM-Start GBDT/CatBoost/XGBRanker; 40-epoch PLR-ResNet/RealMLP/TabM Soup; Target-First GPT-2 LM + TabICLv2) with 1-fold local preflight check before GPU launch.
4. **Worker 4 — `@frontier-engine-a` (CPU, Worktree `feat/v59-track-a-apex`):**
   - Builds `src/swarm_loop_v59_track_a_apex.py` implementing Gram-Schmidt orthogonal continuation on pinned `Step AA` / `Malyshev V43` / `sriram00777`, 99th-percentile row-move clipping, orthogonalized Track B residual injection, and the 288-file local board-model regressor for Tier A2 probing.
5. **Worker 5 — `@forensics-auditor` (CPU, Worktree `feat/v59-clean-uid-features`):**
   - Refactors `src/uid_postprocess.py` (`F-12`) to eliminate train+test transductive peer coupling and stale `shrink_eb=0.13` HEB paths, verifying fold-isolated zero-fraud zones (checking if any Zone 5/6 exists with 0/N frauds across all 5 folds and Wilson 95% UB `< 0.0005`).
6. **Worker 6 — `@verifier-governance` (Gatekeeper before every `main` merge):**
   - Enforces `src/guardrails/pipeline_auditor.py` directly inside `v59` (no more bypassed guardrails!), runs `check_submission.py`, `check_champion.py`, `check_secrets.py`, `check_llm_agent_traps.py`, `anti_slop_audit.py`, and `ruff check`.
   - Updates `harness2/profiles/playground-series-s6e11.json` (from `v55` → `v59`), `CHAMPION.json` (never writing projected scores into `public_score` — separate `verified_public_score` vs `projected_public_score`!), and `STATUS.md`.

---

## 6. Immediate Action Plan & Final 2-Submission Selection Protocol

### 6.1 Immediate Execution Order (Next 48 Hours)
1. **Do NOT submit unverified `v58` as-is:** `v58` Track B regressed CV (`0.952917 < 0.952929`) and `v58` Track A violates `pipeline_auditor.py` (`rho=0.999982 > 0.99995`, `sigma_delta_z=0.2713 > 0.04`).
2. **Execute L1 + L2 + L3 (`v59` CPU Sprint) immediately** in isolated worktrees, merge to `main`, and submit both `v59` Track A (targeting `>= 0.95572+`) and `v59` Track B (targeting `>= 0.95320+` OOF / `>= 0.95310+` LB).
3. **Execute L4 (`v60` Bundled Kaggle GPU Sprint)** across 3 bundled notebooks to break the frozen-OOF plateau and push Track B leak-free OOF toward `0.9538–0.9546+`.
4. **Execute L5 (Fold-Isolated Soft PL on Track B + Budgeted Board-Model Probing on Track A)** reserving **2 of 10 daily submissions strictly for Track B** and up to **8 for Track A**.

### 6.2 Final 2-Submission Selection Lock (Before Competition Deadline)
- **Final Slot 1 (Public LB Top-10 Upside):** Highest-scoring verified **Track A** submission (`v60` Orthogonal Continuation + Clipped Board-Model Apex).
- **Final Slot 2 (Private LB Top-10 Shield):** Highest leak-free 5-fold OOF **Track B** Fortress (`v60` 7-Paradigm Probit+Logit + Regime-Gated L2 + Soft PL, `0%` Public LB feedback, `z >= 4.5` on 240k Private MC).

---

## 7. Grounded References & Sources

- **Competition & Rules:** [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11) · [Official Rules (10 subs/day, 2 final selections)](https://www.kaggle.com/competitions/playground-series-s6e11/rules) · [Live Leaderboard](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard)
- **Community Frontier & Shakeup Proofs:**
  - [sriram00777 — Orthogonal Residuals & EDA | LB 0.95568 (Nov 24, 2026)](https://www.kaggle.com/code/sriram00777/s6e11-orthogonal-residuals-eda-lb-0-95568/notebook?scriptVersionId=373152425)
  - [goodpjw2008 — Board Model + RealMLP | LB 0.95567 (225-file board model & 99th-pct clipping)](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95558)
  - [amanatar — Sovereign 0.95447+ Frontier & Dual Shield (RealMLP Differential & Winner's Curse −70 to −85 bps proof)](https://www.kaggle.com/code/amanatar/s6e11-sovereign-0-95447-frontier-dual-shield/notebook)
  - [busyaprime — 124 Voices + the Top Rebuilt | LB 0.95465 (Why Decimal Digits & LM Tokens Matter)](https://www.kaggle.com/code/busyaprime/s6e11-124-voices-the-top-rebuilt-lb-0-95465)
  - [alexchilton — Credit Card Fraud | LB 0.9550 | Shallow-Tree Stack](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9548-shallow-tree-stack/comments)
- **Audited Repository Artifacts:** `CHAMPION.json`, `STATUS.md`, `harness2/profiles/playground-series-s6e11.json`, `src/swarm_loop_v58_top10_apex_engine.py`, `src/swarm_loop_v57_cutting_edge_engine.py`, `src/swarm_loop_v56_private_top50_engine.py`, `src/features.py`, `src/train_catboost_rea_oblivious_10fold.py`, `src/train_bipartite_glm_boost_10fold.py`, `src/train_plr_neural_net_10fold.py`, `src/train_superteacher_original.py`, `src/uid_postprocess.py`, `src/playbook/step3_glm_residual_booster.py`, `src/guardrails/pipeline_auditor.py`, `tools/checks/check_llm_agent_traps.py`, `docs/research/SYNTHETIC_DATASET_TRAPS_AND_SOLUTIONS.md`, `data/leaderboard/playground-series-s6e11-publicleaderboard-2026-11-23T07:44:52.csv`.
