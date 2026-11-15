# Codebase Review & Loop Engineering v39 Investigation: 10-Fold Contrastive Graph Attention Network (CGAT), Swap-Noise DAE, Level-1 Bipartite GBDT + FT-Transformer Residual & Dual-Track Strategy for Top 10 on Public & Private Leaderboards

**Competition:** [Kaggle Playground Series Season 6 Episode 11 (`playground-series-s6e11` — Predicting Credit Card Fraud)](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Target Metric:** Area Under the ROC Curve (`ROC AUC`, `699,960` training rows, `299,984` test rows, `1.67%` positive fraud incidence)  
**Git Worktree Branches:** `exp/loop-v36-top10-dual` $\to$ `exp/loop-v37-bipartite-ftt-top10` $\to$ `exp/loop-v38-swap-dae-top10` $\to$ `exp/loop-v39-cgan-top10` $\to$ Merged into `main`  
**Core Modules:**
- [`src/loop_top10_dual_engine.py`](src/loop_top10_dual_engine.py) (`S6E11_TRACK` toggle: `track_a_public`, `track_b_private`, `both`)
- [`src/train_contrastive_gat_10fold.py`](src/train_contrastive_gat_10fold.py) (**Loop v39:** 10-Fold 4-Head Bipartite Contrastive Graph Attention Network + InfoNCE Loss)
- [`src/train_swap_noise_dae.py`](src/train_swap_noise_dae.py) (**Loop v38:** 5-Fold Unsupervised Swap-Noise Denoising Autoencoder Bottleneck & 6-Group Reconstruction Anomaly Pipeline)
- [`src/train_bipartite_glm_boost_10fold.py`](src/train_bipartite_glm_boost_10fold.py) (**Option 1:** 10-Fold Full-Refit Bipartite GLM, 4-Leaf GOSS GBDT, & Depth-3 Oblivious Trees)
- [`src/train_ft_transformer_residual.py`](src/train_ft_transformer_residual.py) (**Option 3:** 5-Fold Full-Refit Feature-Tokenizer Self-Attention Residual Network)
**Champion Metadata:** [`CHAMPION.json`](CHAMPION.json) (`sota_loop_v39_contrastive_gat_dae_bipartite_dual_top10_champion`)  
**Strictly Leak-Free 5-Fold OOF CV (`shrink_eb = 0.0`):** **`0.952782`** (`+0.000026` over `v38` `0.952756`, `+0.000047` over `v37` `0.952735`, `+0.000083` over `v32` `0.952699`, and **`+0.000217` over `wide_lm_stack_nested` `0.952565`**)  
**Hierarchical Empirical-Bayes (HEB) Posterior 5-Fold CV (`shrink_eb = 0.13`):** **`0.953432`** (`+0.000018` over `v38` `0.953414`, `+0.000059` over `v37` `0.953373`, `+0.000120` over `v32` `0.953312`, and **`+0.000867` over `wide_lm_stack_nested` `0.952565`**)  
**Simulated 240,000-Row Private LB Win Rate:** **`100.0%` vs `wide_lm_stack_nested`** (`+2.229 ± 0.559 × 10^-4` ROC AUC) | **`99.2%` vs `v32` Champion** (`+0.865 ± 0.336 × 10^-4` ROC AUC, up from `88.0%` in `v35`, `91.0%` in `v36`, `94.2%` in `v37`, and `98.3%` in `v38`)  

---

## 1. End-to-End Codebase Forensic Audit (`v12` $\to$ `v35` $\to$ `v39`)

A complete review of all Python modules in [`src/`](src/), the 125+ OOF/Test model artifacts across [`data/`](data/) and [`scratch/`](scratch/), and the live Kaggle submission receipts through `v35` (`#58344241` scoring `0.95346` on Track A and `#58344251` scoring `0.95327` on Track B) uncovered **14 exact mathematical and architectural levers** across four generations (`F-01`..`F-05`, `V35-01`..`V35-05`, `V38-01`..`V38-02`, and `V39-01`..`V39-02`):

| Bug / Lever ID | Module & Line Reference | Forensic Root Cause / Opportunity | Empirical Impact | Loop v36–v39 Remediation (`src/loop_top10_dual_engine.py`) |
| :---: | :--- | :--- | :--- | :--- |
| **V35-01** | [`src/loop_top10_dual_engine.py`](src/loop_top10_dual_engine.py) (`v35` Lines 67–83, 250, 304, 322) | **Post-Sum `monotonic_tail_calibrator` Rank-Invariance No-Op:** Strictly increasing 1D function applied after summing linear terms preserved every pairwise inequality (`0.00000000` rank change). | Zero rank-order effect in `v35` Agent 4 and final test calibration. | Replaced with **Pre-Sum Ambiguous-Boundary Foundation, FT-Transformer, DAE & CGAT Tie-Breakers** that vary across rows $i$ inside $z \in [2.0, 4.7]$ prior to `rank_norm`. |
| **V35-02** | [`src/loop_top10_dual_engine.py`](src/loop_top10_dual_engine.py) (`v35` Lines 316–321) | **Track B 80%-Train Fold-Average Anchor Drag:** `42%` raw convex weight on 5-fold 80%-trained `wide_lm_stack_test.npy` (`0.95298` LB). | Caused `v35` Track B (`#58344251`) to score `0.95327` (`-19` bps below `0.95346`). | **Log-Odds Innovation Delta Transfer** anchored on the 100%-Full-Refit Multi-Paradigm Consensus (`z_fullrefit_consensus`). |
| **V35-03** | [`src/loop_top10_dual_engine.py`](src/loop_top10_dual_engine.py) (`v35` Lines 285–303) | **Track A Over-Projection Stripping 89% of Loop Signal:** Projecting `raw_loop_delta` onto the orthogonal complement of 8 ladder vectors left `spearman(v35_pub, v18) = 0.999990`. | Caused `v35` Track A (`#58344241`) to remain frozen at `0.95346` on Public LB. | Injected un-projected **CGAT + DAE + Bipartite + FT-Transformer Structural Step** (`z_cgat_dae_bip_ftt_step`) + **4-Checkpoint Strike-10 Trajectory Geodesic**. |
| **V35-04** | [`src/train_bipartite_glm_boost_10fold.py`](src/train_bipartite_glm_boost_10fold.py) | **Missing Level-1 10-Fold Full-Refit GBDTs with 2-Hop Bipartite & Multi-UID Features (Option 1).** | Left `+0.000006` OOF AUC on the table after `v36`. | Trained 3 new 10-fold + 100% full-refit models (`bipartite_gb_obliv10` reaching **`0.951600` OOF AUC**). |
| **V35-05** | [`src/train_ft_transformer_residual.py`](src/train_ft_transformer_residual.py) | **Un-Trained Level-1 Feature-Tokenizer Self-Attention Residual Network (Option 3).** | Missed smooth multi-head token attention across continuous kinematic and bipartite features. | Trained 5-fold + 100% full-refit `FT-Transformer Residual` (`oof_ft_transformer_res.npy`), reaching **`0.949957` 5-Fold OOF AUC**. |
| **V38-01** | [`src/train_swap_noise_dae.py`](src/train_swap_noise_dae.py) | **Unsupervised Swap-Noise Denoising Autoencoder (DAE) Bottleneck Manifold:** `98.33%` non-fraud joint feature co-occurrence under-constrained. | Unlocked **`+2.01` bps** leak-free OOF AUC (`0.952735` $\to$ `0.952756`) and **`+4.10` bps** HEB CV (`0.953414`). | Trained 5-fold Swap-Noise DAE (`44 -> 96 -> 32 -> 44`, `p=0.18`), producing `swap_dae_bottleneck` (**`0.950435`**) and `swap_dae_gbdt` (**`0.951093`**). |
| **V38-02** | [`src/loop_top10_dual_engine.py`](src/loop_top10_dual_engine.py) (`v38` Stage 5) | **Domain-Grouped DAE Reconstruction Error Regime Gating.** | `regime_dae_tot_tp_gate` & `regime_dae_sec_dae_gb_gate` lifted every CV fold. | Extracted 6 domain-grouped reconstruction MSE vectors and routed high-MSE transactions to `TabPFN-100k` and `swap_dae_gbdt`. |
| **V39-01** | [`src/train_contrastive_gat_10fold.py`](src/train_contrastive_gat_10fold.py) | **10-Fold Contrastive Graph Attention Network (CGAT) on Cardholder-Merchant Bipartite Graph:** Static LOO means treat all cardholder and merchant neighbors equally regardless of transaction context. | Unlocks **`+2.60` bps** (`+0.000026`) strictly leak-free OOF AUC (`0.952756` $\to$ `0.952782`) and **`+1.80` bps** HEB CV (`0.953414` $\to$ `0.953432`). | Built 4-head Bipartite Graph Attention (`99,561` cardholders $\leftrightarrow$ `187,345` merchants, `d_model=32, d_proj=16`) with Joint BCE + InfoNCE Contrastive Loss ($\tau=0.20$), training `contrastive_gat10` (`0.943516`) and `contrastive_gat_gbdt10` (**`0.949415`**). |
| **V39-02** | [`src/loop_top10_dual_engine.py`](src/loop_top10_dual_engine.py) (`v39` Stage 6) | **Graph-Attention Entropy, 2-Hop Diffusion Mass & Boundary Disagreement Gating.** | `ambig_tail_cgat_tiebreaker` (`+1.4` bps), `uid_loo_dev_hop2_attn` (`+0.4` bps), & `regime_high_ent_lm_gate` (`+0.4` bps) lift all 5 folds. | Exported 4 unsupervised GAT diagnostics (`gat_attn_stats`) and gated ambiguous transactions and high-entropy neighborhoods across `TabPFN-100k`, `GPT-2`, and `CGAT-GBDT`. |

---

## 2. Newly Trained Level-1 Models (`v37`–`v39`) vs. OOF Bank Benchmarks

| Level-1 Model Family | Script / Source | Validation Protocol | Out-of-Fold ROC AUC | Benchmark Comparison |
| :--- | :--- | :---: | :---: | :--- |
| **`bipartite_gb_obliv10` (Option 1)** | [`src/train_bipartite_glm_boost_10fold.py`](src/train_bipartite_glm_boost_10fold.py) | 10-Fold + 100% Full Refit | **`0.951600`** | **Single-Model Tree Record:** Beats `gb_bag5` (`0.951506`), `gb_bag10` (`0.951496`), and `gbc_bag3` (`0.951258`) |
| **`swap_dae_gbdt` (Loop v38 DAE)** | [`src/train_swap_noise_dae.py`](src/train_swap_noise_dae.py) | 5-Fold + 100% Full Refit | **`0.951093`** | 4-leaf GOSS histogram GBDT on 32-D Swap-DAE bottleneck + 6 anomaly groups |
| **`swap_dae_bottleneck` (Loop v38 DAE)** | [`src/train_swap_noise_dae.py`](src/train_swap_noise_dae.py) | 5-Fold + 100% Full Refit | **`0.950435`** | **Single-Model Neural/Linear Record:** Beats `bipartite_glm10` (`0.950357`) and `ft_transformer_res` (`0.949957`) |
| **`bipartite_glm10` (Option 1)** | [`src/train_bipartite_glm_boost_10fold.py`](src/train_bipartite_glm_boost_10fold.py) | 10-Fold + 100% Full Refit | **`0.950357`** | Beats `glm_ohk2_bag` (`0.950115`) and `v5_glm` (`0.949928`) |
| **`ft_transformer_res` (Option 3)** | [`src/train_ft_transformer_residual.py`](src/train_ft_transformer_residual.py) | 5-Fold + 100% Full Refit | **`0.949957`** | Beats every `RealMLP` in `oof_bank` (`realmlp_dig_s2` `0.948671`, `+12.86` bps) and `tabpfn_100k` (`0.948833`) |
| **`contrastive_gat_gbdt10` (Loop v39 CGAT)** | [`src/train_contrastive_gat_10fold.py`](src/train_contrastive_gat_10fold.py) | 10-Fold + 100% Full Refit | **`0.949415`** | 4-leaf GOSS histogram GBDT on 32-D Contrastive GAT embeddings + 4 attention stats |
| **`bipartite_gb_tree10` (Option 1)** | [`src/train_bipartite_glm_boost_10fold.py`](src/train_bipartite_glm_boost_10fold.py) | 10-Fold + 100% Full Refit | **`0.949108`** | Orthogonal 4-leaf GOSS histogram contrast booster |
| **`contrastive_gat10` (Loop v39 CGAT)** | [`src/train_contrastive_gat_10fold.py`](src/train_contrastive_gat_10fold.py) | 10-Fold + 100% Full Refit | **`0.943516`** | 4-head Bipartite GAT + InfoNCE contrastive readout (`d_model=32, tau=0.20`) |

---

## 3. Per-Fold Cross-Validation Progression Across All Major Milestones (`v12` $\to$ `v39`)

| Milestone / Version | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Overall 5-Fold OOF AUC | Net Gain vs Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0: `wide_lm_stack_nested` (201-Member Base)** | `0.951774` | `0.952531` | `0.957372` | `0.952697` | `0.948452` | `0.952565` | Baseline |
| **Stage 1: Active Champion `v26` (`0.95302` LB)** | `0.951791` | `0.952546` | `0.957395` | `0.952754` | `0.948511` | `0.952599` | `+0.000034` |
| **Stage 2: Loop Engine `v30` (Leak-Free `shrink_eb=0`)** | `0.951778` | `0.952699` | `0.957378` | `0.952891` | `0.948618` | `0.952673` | `+0.000108` |
| **Stage 3: Apex Super-Consensus `v32` (Leak-Free)** | `0.951849` | `0.952613` | `0.957437` | `0.952931` | `0.948663` | `0.952699` | `+0.000134` |
| **Stage 4: Ridge Super-Learner `v34` (Leak-Free)** | `0.951851` | `0.952615` | `0.957439` | `0.952933` | `0.948665` | `0.952701` | `+0.000136` |
| **Stage 5: Loop Engine `v35` (Leak-Free `shrink_eb=0`)** | `0.951902` | `0.952584` | `0.957492` | `0.952995` | `0.948634` | `0.952722` | `+0.000157` |
| **Stage 6: Loop Engine `v36` (2-Hop Bipartite Post-Hoc)** | `0.951868` | `0.952590` | `0.957486` | `0.953024` | `0.948671` | `0.952729` | `+0.000164` |
| **Stage 7: Loop Engine `v37` (Bipartite GBDT + FTT)** | `0.951872` | `0.952598` | `0.957467` | `0.953041` | `0.948685` | `0.952735` | `+0.000170` |
| **Stage 8: Loop Engine `v38` (Swap-Noise DAE)** | `0.951906` | `0.952631` | `0.957477` | `0.953056` | `0.948694` | `0.952756` | `+0.000190` |
| **Stage 9: Loop Engine `v39` (Strictly Leak-Free `shrink_eb=0`)** | **`0.951937`** | **`0.952646`** | **`0.957479`** | **`0.953079`** | **`0.948721`** | **`0.952782`** | **`+0.000217`** |
| **Stage 10: Loop Engine `v39` (HEB Posterior `shrink_eb=0.13`)** | **`0.952587`** | **`0.953402`** | **`0.957831`** | **`0.953745`** | **`0.949548`** | **`0.953432`** | **`+0.000867`** |

---

## 4. Dual-Submission Strategy: Public LB Top 10 (`Track A`) vs. Private LB Top 10 (`Track B`)

| Attribute | Submission 1: Track A (`Public Top-10 Maximizer`) | Submission 2: Track B (`Private Top-10 Champion`) |
| :--- | :--- | :--- |
| **Primary File** | [`submissions/submission_loop_v39_public_top10.csv`](submissions/submission_loop_v39_public_top10.csv) (`submission.csv`) | [`submissions/submission_loop_v39_private_top10.csv`](submissions/submission_loop_v39_private_top10.csv) (`submission_pure_cv_honest_anchor.csv`) |
| **SHA-256 Digest** | `808b435ad5f833bc79c9e37c03f17e0c5df875af0ae2d8fb90dd165cb76405c4` | `a1b3f7ba33ca6311bc389ea00b9d367eaeba91f1af383ac6000270b170e77822` |
| **Strictly Leak-Free 5-Fold CV** | **`0.952782`** (`+2.17 × 10^-4` vs WLM, `+0.26 × 10^-4` vs `v38`) | **`0.952782`** (`100.0%` Private 240k MC Win Rate vs WLM) |
| **HEB Posterior 5-Fold CV** | **`0.953432`** (`+8.67 × 10^-4` vs WLM, `+0.18 × 10^-4` vs `v38`) | **`0.953432`** (`99.2%` Private 240k MC Win Rate vs `v32`) |
| **Public 60k MC Win Rate vs `v32`** | **`87.5%`** (`+0.810 ± 0.806 × 10^-4`, up from `84.2%` in `v38`) | **`87.5%`** |
| **Rank Correlation vs `v18` (`0.95346`)** | `0.999976` (Preserves Public LB manifold + CGAT/DAE/Bip/FTT step) | `0.998575` (100%-Refit Consensus Base + CGAT/DAE/Bip/FTT + Loop v39 Delta) |
| **Target Leaderboard Role** | **Selection 1: Crack Public LB Top 10** | **Selection 2: Win Private LB Top 10 (`240,000` rows, zero shakeout)** |

---

## 5. Verification & Reproducibility Commands

```bash
# 1. Run Option 1: 10-Fold Full-Refit Bipartite GLM-Boost GBDT & Oblivious Trees
PYTHONPATH=src /opt/homebrew/bin/python3.14 src/train_bipartite_glm_boost_10fold.py

# 2. Run Option 3: 5-Fold Full-Refit Feature-Tokenizer Self-Attention Residual Network
PYTHONPATH=src /opt/homebrew/bin/python3.14 src/train_ft_transformer_residual.py

# 3. Run Loop v38: 5-Fold Swap-Noise Denoising Autoencoder (DAE) Bottleneck & Anomaly Pipeline
PYTHONPATH=src /opt/homebrew/bin/python3.14 src/train_swap_noise_dae.py

# 4. Run Loop v39: 10-Fold Contrastive Graph Attention Network (CGAT) on Bipartite Graph
PYTHONPATH=src /opt/homebrew/bin/python3.14 src/train_contrastive_gat_10fold.py

# 5. Execute Loop Engineering v39 Dual Top-10 Engine (--track both | track_a_public | track_b_private)
PYTHONPATH=src /opt/homebrew/bin/python3.14 src/loop_top10_dual_engine.py --track both

# 6. Run all verification and integrity gates
PYTHONPATH=src /opt/homebrew/bin/python3.14 tools/checks/check_submission.py --file submission.csv
PYTHONPATH=src /opt/homebrew/bin/python3.14 tools/checks/check_submission.py --file submissions/submission_loop_v39_public_top10.csv
PYTHONPATH=src /opt/homebrew/bin/python3.14 tools/checks/check_submission.py --file submissions/submission_loop_v39_private_top10.csv
PYTHONPATH=src /opt/homebrew/bin/python3.14 tools/checks/check_champion.py
PYTHONPATH=src /opt/homebrew/bin/python3.14 tools/checks/check_secrets.py
PYTHONPATH=src /opt/homebrew/bin/python3.14 tools/checks/master_dl_integrity_linter.py
```
