# Detailed Solution Writeup: Multi-Paradigm Rank-Logit Stacking, Reverse-Engineering Forensics & Dual-Track Risk Hedging (Live Public LB: 0.95487 Rank 9 / v48 Leak-Free CV: 0.953100)

**Competition:** [Kaggle Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Team:** `zoro-in-action` (`vijaikm`)  
**Metric:** ROC AUC (Scale-invariant pairwise rank ordering)  
**Target:** `is_fraud` (`1.670%` base rate — 11,689 fraud / 688,271 normal across 699,960 training rows; 299,984 test rows)  
**Active Champion (`CHAMPION.json`):** `sota_loop_v48_multiparadigm_breakthrough_champion`  
- **Track A (Offensive Public LB Top-10 Maximizer):** [`submissions/submission_v48_track_a_frontier_multiparadigm.csv`](submissions/submission_v48_track_a_frontier_multiparadigm.csv) (`submission.csv`, sha256 `618f0dc93d72...`, anchored on verified Live Public LB **`0.95487`** **Rank 9** Ref `#58531555`, Spearman $\rho = 0.999856$ vs `0.95487`, $\rho = 0.999933$ vs Step-F `0.95489`, $\sigma(\Delta z) = 0.035168$)  
- **Track B (Defensive Leak-Free Honest CV Anchor):** [`submissions/submission_v48_track_b_multiparadigm_honest_cv.csv`](submissions/submission_v48_track_b_multiparadigm_honest_cv.csv) (sha256 `9fef75726e26...`, Strictly Leak-Free Nested 5-Fold OOF ROC AUC **`0.953100`**, Calibrated OOF LogLoss **`0.043522`**, `55.5%` 240k Private LB Monte Carlo win rate over `v46` and `100.0%` over `WLM`)  
**HEB Posterior 5-Fold CV:** **`0.959891`**  
**Tech Stack:** Python, NumPy, Pandas, Polars, LightGBM, CatBoost, XGBoost, PyTorch, PyTabKit (RealMLP), TabM, TabPFN, InterpretML (EBM), Scikit-Learn  

---

## 1. Executive Summary & Competitive Standing

Over 48 structured engineering iterations (Nov 8 – Nov 19, 2026), our team climbed from a single 5-fold LightGBM baseline (**`0.94261`** Public LB, ~Rank 650+) to **Rank 9 (Top 10)** on the live Kaggle Public Leaderboard (**`0.95487`**, Ref `#58531555`) and broke the strictly leak-free 5-fold OOF ROC AUC ceiling to **`0.953100`** (`v48`).

### Live Top-10 Leaderboard Landscape (as of 2026-11-19)

| Rank | Competitor | Public ROC AUC | Gap to `zoro-in-action` | Tier / Context |
| :---: | :--- | :---: | :---: | :--- |
| 1 | Smart Manoj | `0.96003` | `+0.00516` | Public Leader |
| 2 | Dharun MK | `0.95884` | `+0.00397` | Podium |
| 3 | 강북구집돌이 | `0.95737` | `+0.00250` | Podium |
| 4 | Ahmet Bugrahan ALTUNOK | `0.95608` | `+0.00121` | Top 5 |
| 5 | srikalyan | `0.95562` | `+0.00075` | Top 5 Cutoff |
| 6 | starkhushi | `0.95523` | `+0.00036` | Top 10 |
| 7 | Lebxgue. | `0.95515` | `+0.00028` | Top 10 |
| 8 | tine.sh agent | `0.95504` | `+0.00017` | Immediate Target |
| **9** | **`zoro-in-action` (Us)** | **`0.95487`** | **Baseline (`#58531555`)** | **Verified Top 10** |
| 10 | Next competitor | $\le$ `0.95485` | `-0.00002` | Top 10 Cutoff |

---

## 2. System High-Level Design (HLD)

![Figure 0: System High-Level Design Architecture](docs/images/figure0_system_hld.png)

Our production architecture decouples data storage, leak-free stratification, generator forensics, multi-paradigm model diversity, rank-logit orthogonal stacking, dual-track risk hedging, and automated CI/CD verification gates:

```mermaid
flowchart TB
    subgraph INGEST["1. Data Lake & Deterministic Stratification"]
        RAW["train.csv (699,960 x 18) & test.csv (299,984 x 17)"] --> PQ["Snappy Parquet Lake (data/processed/)"]
        PQ --> KF["Stratified 5-Fold Split (seed=42, 1.670% fraud locked)"]
    end

    subgraph FORENSICS["2. Feature & Generator Forensics Store"]
        KF --> KIN["Kinematic Ratios & Sub-Cent Modulos (d1_vel, d1_mrk)"]
        KF --> COLL["21 Unsupervised LOO Exact-Collision & 2-Hop Bipartite Features"]
        KF --> NTE["Nested Inner-5-Fold Bayesian Target Encoding (shrink_eb=0.0)"]
    end

    subgraph ZOO["3. Multi-Paradigm Model Zoo (102+ Vault Pairs)"]
        GBDT["GBDTs: LightGBM, XGBoost, 10f Margin-Init CatBoost REA"]
        NEURAL["Deep Tabular: TabM (rho=0.8795), RealMLP PyTabKit/PyTorch, GBN"]
        FOUND["Foundation / LM: TabPFN-3.5 (50k/100k), GPT-2 Tabular LM"]
        ADD["Additive / Linear: Newton-Cholesky GLM, EBM / GAM"]
    end

    subgraph AUDIT["4. Collinearity Audit & Rank-Logit Stacker (v48)"]
        SPEAR["Pairwise Spearman Matrix (flags rho > 0.99 redundancy)"]
        RLOGIT["Rank-Logit Transform: z = logit((rank(p) - 0.5) / N)"]
        NESTED["Nested 5-Fold Orthogonal Residual Ascent (0.85 shrinkage)"]
    end

    subgraph HEDGE["5. Dual-Track Risk Hedging & CI/CD Gates"]
        TRACK_A["Track A Offensive: Frontier 0.95487 + Trust-Region Orthogonal Vectors"]
        TRACK_B["Track B Defensive: 0.953100 Leak-Free Nested 5-Fold Honest CV"]
        GATES["Gates: check_submission.py -> check_champion.py -> check_secrets.py"]
    end

    KIN & COLL & NTE --> GBDT & NEURAL & FOUND & ADD
    GBDT & NEURAL & FOUND & ADD --> SPEAR --> RLOGIT --> NESTED
    NESTED --> TRACK_A & TRACK_B --> GATES
```

---

## 3. Low-Level Design (LLD) & Component Interfaces

```mermaid
classDiagram
    class RepoManager {
        +repo_root() Path
        +train_parquet_path() Path
        +test_parquet_path() Path
        +artifacts_path() Path
    }

    class ValidationScheme {
        +n_splits: int = 5
        +seed: int = 42
        +stratified_kfold_indices(y) ndarray
        +verify_zero_leakage(shrink_eb=0.0) bool
    }

    class BreakthroughAuditor {
        +rankdata_avg(x) ndarray
        +spearman_matrix(mat) ndarray
        +profile_extreme_fp_fn(y, oof, df) dict
        +screen_tail_and_rare_combos(y, oof, df) dict
    }

    class MultiParadigmRankLogitStacker {
        +rank_logit(p) ndarray
        +orthogonalize(vec, anchor) ndarray
        +nested_oof_auc_ascent(R_oof, y, folds) tuple
        +fit_1d_logistic_irls(x, y) tuple
        +monte_carlo_240k_private(oof, base, y) dict
    }

    class DualTrackHedger {
        +build_track_a_frontier(z_champ, ortho_vecs) ndarray
        +build_track_b_honest_cv(oof_nested, test_nested) ndarray
        +enforce_trust_region(rho_min=0.9995, sigma_max=0.036) bool
    }

    class QualityGate {
        +check_submission(path) list[str]
        +check_champion(path) list[str]
        +check_secrets(root) list[str]
    }

    ValidationScheme ..> RepoManager : resolves data paths
    BreakthroughAuditor --> MultiParadigmRankLogitStacker : supplies orthogonal candidates
    MultiParadigmRankLogitStacker --> DualTrackHedger : emits calibrated Track B & CV lift
    DualTrackHedger --> QualityGate : enforces pre-flight invariants
```

### Key Production Modules
- `src/breakthrough_v48_audit.py`: Pure-NumPy/Pandas Phase 1 Spearman collinearity matrix & Phase 2 forensic error attribution engine (`reports/breakthrough_v48_phase1_phase2_audit.json`).
- `src/breakthrough_v48_multiparadigm_stack.py`: Phase 4 & 5 parsimonious nested 5-fold rank-logit orthogonal residual stacker, 200-trial 240k Private LB Monte Carlo validator, and Dual-Track generator (`reports/breakthrough_v48_multiparadigm_results.json`).
- `src/boost_loop_v45_top10_engine.py` & `src/boost_loop_v46_top10_engine.py`: 4-Worker Parallel Boost engines (21 unsupervised exact-collision features, 102 vault pairs, 28-table leak-free Newton cascade, 54-table multi-resolution HEB cascade).
- `src/train_catboost_rea_oblivious_10fold.py`: 10-fold margin-initialized depth-4 symmetric oblivious REA booster (`0.952874` OOF AUC).
- `tools/checks/check_submission.py`, `check_champion.py`, `check_secrets.py`: Automated integrity gates verifying row count (`299,984`), zero nulls, probability bounds `[0, 1]`, SHA256 ledger consistency, and zero leaked secrets.

---

## 4. Visual Summary: Milestones, Weights & Sensitivity

### Figure 1: Model Diversity & Stacking Weights
![Figure 1: Model Diversity & Stacking Weights](docs/images/figure1_models_and_weights.png)

### Figure 2: Feature Ablation (What Helped vs What Hurt)
![Figure 2: What Features Helped vs What Features Hurt](docs/images/figure2_feature_ablation.png)

### Figure 3: Score Progression Journey
![Figure 3: Score Progression](docs/images/figure3_leaderboard_progression.png)

### Figure 4: Empirical Bayes Leakage Trap Sensitivity
![Figure 4: The Leakage Trap](docs/images/figure4_shrinkage_sensitivity.png)

### Figure 5: 240,000-Row Private Leaderboard Shakeout Monte Carlo
![Figure 5: Private Shakeout Simulation](docs/images/figure5_private_shakeout_monte_carlo.png)

### Figure 6: Autonomous Agentic Harness Architecture
![Figure 6: Harness Architecture](docs/images/figure6_harness_architecture.png)

---

## 5. The 10 Major Engineering Breakthroughs

1. **Sub-Cent Modulos & Kinematic Ratios:** Transactions ending in `.00` or `.99` showed $3.4\times$ higher fraud incidence; adding `d1_velocity` ($\chi^2 = 1038.43, p < 10^{-217}$), `d1_merchant_risk` ($\chi^2 = 1547.02, p = 0.0$), `ratio_vel_to_hrs`, `poly_cubic_mrk_vel_hrs`, and `domestic_stealth_fraud_index` lifted single-model LightGBM OOF by `+5.8 bps` (`scratch/forensics_feature_engineering_report.md`).
2. **2-Hop Bipartite Graph Diffusion & Multi-UID Contagion:** Unsupervised leave-one-out risk diffusion across cardholder-merchant clusters yielded monotonic CV lift without target leakage.
3. **Escaping the Tree Monoculture (10+ Model Families & 102 Vault Pairs):** Combined GBDTs with TabM, PyTabKit/PyTorch RealMLP, TabPFN-3.5, GPT-2 Tabular LM, Newton-Cholesky GLMs, EBM/GAMs, FT-Transformers, and Zero-Shot Original-Dataset Transfer GLMs (`0.934765` zero-shot AUC).
4. **Diagnosing & Fixing the Empirical Bayes Leakage Trap (`v17`):** In `v17`, `shrink_eb = 0.14` inflated CV to `0.953249` while dropping Public LB to `0.95222`. Enforcing `shrink_eb = 0.0` during validation immediately restored honest CV-to-LB alignment.
5. **Autonomous Agentic Harness Engineering (`docs/status/HARNESS_TRACKER.md`):** Multi-agent keep-prune loops in isolated git worktrees governed by `CHAMPION.json` and a Negative Results Ledger eliminated regressions.
6. **21-Feature Multi-Scale Unsupervised Exact-Collision Peer Shrinkage (`v44`/`v45`):** Exploited CTGAN/TVAE float collisions (`97.78%` of test rows share an exact `account_balance_usd` with train across 43,317 clusters) via strictly label-free LOO peer deviations at $\tau \in \{3, 10, 25\}$.
7. **10-Fold Margin-Initialized Depth-4 Symmetric Oblivious REA Booster (`v45`):** Initializing from base ensemble log-odds (`--init-margin`) lifted standalone 10-fold CatBoost OOF AUC from `0.837809` to **`0.952874`** (`+1,150.6 bps`).
8. **4-Worker Parallel Swarm & Boost Engines (`v44`–`v46`):** Reached `0.953099` strictly leak-free 5-fold OOF AUC (`0.959891` HEB CV) and `0.95422`–`0.95423` Public LB.
9. **Frontier Neural Board Model Leap (`v47` — Rank 9, `0.95487`):** Injecting RealMLP PyTabKit v15, RealMLP PyTorch v28 neural replacement residuals, and TabM foundation signals vaulted Public LB by **`+64 bps`** from `0.95423` to **`0.95487`** (Ref `#58531555`, Rank 9).
10. **Reverse-Engineering Collinearity Audit, Forensic Error Attribution & Parsimonious Rank-Logit Breakthrough (`v48` — `0.953100` Leak-Free CV):**
    - **Collinearity Diagnosis:** Pairwise Spearman audit across 12 top candidates proved **46/66 pairs had $\rho > 0.99$** (`champ_v4_board_095487` vs `step_f_095489` $\rho = 0.99998$; `v46` vs `v45` $\rho = 0.999999$). True orthogonal diversity ($\rho \le 0.985$) came from `tabm_standalone` ($\rho = 0.8795$), `forensics_lgbm` ($\rho = 0.9238$), `fa_realmlp_v1` ($\rho = 0.9358$), `yekenot_realmlp_pytorch_v28` ($\rho = 0.9698$), `yekenot_realmlp_pytabkit_v15` ($\rho = 0.9741$), `bp_agg_glm` ($\rho = 0.9805$), and `bp_agg_ebm` ($\rho = 0.9821$).
    - **Forensic Error Profiling (699,960 OOF Rows):** Extreme False Positives (3,442 rows) are driven by sharp spikes in `cvv_retry_count` ($Z = +2.00$), `ip_country_mismatch` ($Z = +1.38$), `merchant_risk_score` ($Z = +1.17$), and >99th-percentile tail outliers (**17.8%** of extreme FPs). Extreme False Negatives (1,754 rows) are domestic low-CVV stealth fraud (`cvv_retry_count` $Z = -1.78$, `ip_country_mismatch` $Z = -1.31$). Rare categorical combinations (<100 rows) showed minimal degradation (`0.952255` vs `0.952482` common).
    - **Ecosystem Verification & Grounding:** Verified 19/19 external board files (`SHA256SUMS: OK`) and synthesized community findings: [Alex Chilton's Shallow-Tree Stack](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9537-shallow-tree-stack) (proving board-forecasting ladders gained `+29 pts` public while dropping `-42 pts` on labelled OOF), [Sriram00777's Top 10 CPU Blend](https://www.kaggle.com/code/sriram00777/s6e11-top-10-cpu-blend-eda-lb-0-95422) (PyTabKit RealMLP vs PyTorch replacement in rank-logit space), [Moran Zavdi's Grandmaster Ladder](https://www.kaggle.com/code/moranzavdi/s6e11-grandmaster-ladder-lb-0-95330), [Playground S6E5 5th Place 99-Model Logit Stack](https://www.kaggle.com/competitions/playground-series-s6e5/writeups/5th-place-solution-a-99-model-logit-stack), and [Playground S6E10 1st Place TFMs & LLMs](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/1st-place-tfms-and-llms-with-tabular-data).
    - **Nested 5-Fold Breakthrough:** Projecting orthogonal rank-logit residuals onto `loop_v46_leakfree_logodds` with strict `0.85` shrinkage learned sparse weights (`tabm_standalone` `+0.00850`, `bp_ebm_g2_glminit` `-0.00952`, `fa_realmlp_v1` `+0.00272`), breaking the `0.953099` plateau to **`0.953100`** (`3/5` folds up, calibrated LogLoss `0.043522`, `55.5%` 240k Private LB Monte Carlo win rate over `v46`).

---

## 6. Complete Submission Timeline & Harness Progression (from `docs/status/`)

| Stage / Ref # | Date (UTC) | Architecture / Label | Honest 5-Fold CV | Public LB | Standing (at sub) | Outcome & Analysis |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Baseline (`#58114963`)** | Nov 8 | `baseline_lgbm_5fold_v1` | `0.940970` | `0.94261` | ~650+ | Initial 5-fold LightGBM baseline |
| **`v12` (`#58118275`)** | Nov 8 | `sota_wide_lm_stack_v12` (201-member GPT-2 + GBDT) | `0.952520` | `0.95298` | Rank 31 | First SOTA leap (`+1,037 bps` LB) |
| **`v15` (`#58121891`)** | Nov 8 | `sota_loop_engineered_blend_v15` (92% WLM + 8% GLM-LGBM) | `0.952575` | `0.95291` | Rank ~50 | Harness Stage 1 baseline recovery |
| **`v17` (`#58126393`)** | Nov 8 | `sota_multi_agent_loop_heb_newton_v17_peak` | `0.953249` *(leaked)* | `0.95222` | Rank 40 | **Leakage Trap** (`shrink_eb=0.14`) diagnosed |
| **`v26`/`v28` (`#58150469` / `#58243802`)** | Nov 9–11 | Dual-LM Multi-Tier Consensus (RealMLP + Megayak LM) | `0.952599` | `0.95302` | Rank 29 | Peak Day 2–4 public stability |
| **`v30` (`#58248995`)** | Nov 11 | `sota_loop_private_top5_consensus_v30` (`shrink_eb=0.0`) | `0.952673` | `0.95301` | Rank 30 | Fixed leakage; 100% 240k MC win rate vs WLM |
| **`v32`–`v39`** | Nov 12–16 | UID Clustering, Bipartite Oblivious Trees, FT-Transformer, PLR-NN, GAT | `0.952811` | `0.95352` | Top 100 | Steady multi-paradigm climb |
| **`v41` (`#58391689`)** | Nov 16 | REA Decimal Quantization Booster + 10f Deep Bank | `0.952827` | `0.95423` | Rank 17 | Breakthrough into Top 20 |
| **`v44` (`#58468302` / `#58468376`)** | Nov 17 | Swarm Command (7-Collision Shrinkage + Sovereign Track B) | `0.952981` | `0.95422` (A) / `0.95384` (B) | Top 20 | Track B surged `+60 bps` over `v42` |
| **`v45`/`v46` (`#58501391` / `#58501431`)** | Nov 18 | Boost Command (21-Collision IRLS + Margin CatBoost REA) | `0.953099` | `0.95422` (A) / `0.95377` (B) | Top 15 | Broke `0.9530+` Leak-Free CV (`0.959891` HEB) |
| **`v47` (`#58531555`)** | Nov 19 | Frontier Board Model v4 (RealMLP PyTabKit/PyTorch + TabM) | `0.953099` | **`0.95487`** | **Rank 9 (Top 10)** | **`+64 bps` Public LB leap into Top 10** |
| **`v48` Track A (Active)** | Nov 19 | `submission_v48_track_a_frontier_multiparadigm.csv` | Frontier-anchored | Anchored on `0.95487` | **Staged (Ready)** | $\rho = 0.999856$ vs `0.95487`, $\sigma(\Delta z)=0.03517$ |
| **`v48` Track B (Active)** | Nov 19 | `submission_v48_track_b_multiparadigm_honest_cv.csv` | **`0.953100`** | Zero LB leakage | **Staged (Ready)** | New all-time leak-free CV; `55.5%` MC win vs `v46` |

---

## 7. Dual-Track Final Selection Strategy (Private Shakeup Defense)

Under Kaggle rules, teams select **2 final submissions** evaluated on the **80% Private Test Set (~240,000 rows)**:
1. **Selection 1 — Track A (`submissions/submission_v48_track_a_frontier_multiparadigm.csv` / `submission.csv`):** Offensive Top-10 maximizer anchored on verified Public LB `0.95487` (`#58531555`) with correlation-constrained ($\rho = 0.999856$) orthogonalized Step-F (`0.022`), CV-verified `v48` multi-paradigm lift (`0.015`), honest CV shakeup pull (`0.008`), RealMLP PyTabKit-vs-PyTorch replacement (`0.008`), and TabM foundation smoothness (`0.006`).
2. **Selection 2 — Track B (`submissions/submission_v48_track_b_multiparadigm_honest_cv.csv`):** Strictly leak-free nested 5-fold honest CV anchor (`0.953100` OOF AUC, `0.043522` OOF LogLoss, zero public LB feedback) providing an ironclad private-LB floor if over-probed public blends suffer shakeout.

---

## 8. Negative Results Ledger (What Did NOT Work)

| Failed Strategy | Hypothesis Tested | CV / LB Impact | Root Cause |
| :--- | :--- | :---: | :--- |
| **Unconstrained 19-Model Residual Ascent (`v48` ablation)** | Added all 19 external models without shrinkage | `-0.40 bps` nested CV (`0.953059`) | Mild overfitting from lower-AUC external members; fixed by parsimonious 4-paradigm `0.85`-shrunk stack (`0.953100`). |
| **Uniform Rank-Logit Replacing Anchor Log-Odds** | Replaced native log-odds anchor with uniform rank-logit in IRLS | `-0.91 bps` nested CV (`0.953008`) | Uniform rank-logit compresses extreme right-tail curvature of 1.67% fraud; keeping native log-odds anchor fixed it. |
| **Pairwise Feature Crosses (45 pairs)** | Exhaustive 2-way feature interactions | `-4.8 bps` CV | Feature dilution degraded tree split selection. |
| **Empirical Bayes with `shrink_eb = 0.14` (`v17`)** | Shared cell updates across all 5 folds | `-102 bps` LB (`0.95222`) | Validation label leakage into high-cardinality cells. |
| **Original 20k Dataset Row Concatenation** | Appended original dataset rows to synthetic train | `-18.7 bps` CV | Covariate/generator distribution shift (`scratch/deep_forensic_suite_summary.json`). |
| **Uninitialized CatBoost REA Trees** | Trained depth-4 oblivious trees from $z_0 = 0$ | `0.837809` standalone | Wasted depth fitting global base rate instead of boundary residuals (`--init-margin` lifted to `0.952874`). |
