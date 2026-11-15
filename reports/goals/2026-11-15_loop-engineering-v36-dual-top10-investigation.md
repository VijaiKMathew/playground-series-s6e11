# Goal Execution Report: Loop Engineering v36 — Full Codebase Review & Dual Top-10 Public/Private Strategy (`Leak-Free CV 0.952729` | `HEB CV 0.953376`)

**Competition:** [Kaggle Playground Series Season 6 Episode 11 (`playground-series-s6e11` — Predicting Credit Card Fraud)](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Execution Timestamp:** 2026-11-15T16:28:00+05:30  
**Worktree & Branch:** `.worktrees/loop-v36-top10-dual` (`exp/loop-v36-top10-dual` merged into `main`)  
**Engine Module:** [`src/loop_top10_dual_engine.py`](../../src/loop_top10_dual_engine.py) (`S6E11_TRACK` toggle)  
**Master Markdown Guide:** [`TOP10_PUBLIC_AND_PRIVATE_LOOP_ENGINEERING_GUIDE.md`](../../TOP10_PUBLIC_AND_PRIVATE_LOOP_ENGINEERING_GUIDE.md)  

## Summary of Achievements

1. **Full Codebase Forensic Review & Diagnosis of `v35` Live Leaderboard Receipts (`#58344241` & `#58344251`):**
   - **V35-01 (`monotonic_tail_calibrator` Post-Sum Rank-Invariance No-Op):** Proved that applying a strictly increasing 1D function $f(z)$ after summing all model terms and immediately before `roc_auc_fast` or `rank_norm` preserves every pairwise inequality ($z_i < z_j \iff f(z_i) < f(z_j)$) and changes ROC AUC and submission ranks by **`0.000000`**. Replaced with **Pre-Sum Ambiguous-Boundary Foundation Tie-Breakers** (`ambig_tail_found_vs_tree`).
   - **V35-02 (`v35` Track B 80%-Train Fold-Average Anchor Drag $\to$ `0.95327` LB):** Proved that weighting `42%` raw `z_v35_lf_test` (anchored on the 80%-train fold-averaged `wide_lm_stack_test.npy` `0.95298` LB) dragged Track B down by `-19` bps. Remediated via **Log-Odds Innovation Delta Transfer** onto the 100%-Full-Refit Multi-Paradigm Consensus base (`z_fullrefit_consensus`).
   - **V35-03 (`v35` Track A Over-Projection Stripping 89% of Loop Signal $\to$ `corr = 0.999990` with `v18`):** Separated the Loop v36 test delta into **`z_struct_unit`** (Multi-UID Contagion + 2-Hop Bipartite Graph Diffusion + Domain-Regime Gates + Leak-Free Newton Tables, injected un-projected at `+0.45`) and **`ortho_model_delta`**, plus a **4-Checkpoint Strike-10 Trajectory Geodesic** (`s34 -> s37 -> s39 -> s40`).
   - **V35-04 & V35-05 (Unexploited Cross-Archive Models + 2-Hop Bipartite Entity Contagion):** Added 14-family cross-archive screening (`st_v5_glm`, `sb_lgb_fe`), Multi-UID Leave-One-Out Max-Peer Contagion (`uid_loo_max_peer_cbal`), Intra-UID Dispersion Spike (`uid_loo_disp_spike_exact`), **2-Hop Bipartite Cardholder $\leftrightarrow$ Merchant-Cohort Diffusion** (`bipartite_2hop_card_merch`, `+0.000006` OOF AUC in a single step), and Leak-Free Newton Refinement (`[vel x mrk x aut]`).
2. **New Repository Record 5-Fold OOF Cross-Validation (`v36`):**
   - **Strictly Leak-Free 5-Fold OOF ROC AUC (`shrink_eb = 0.0`):** **`0.952729`** (`+0.000007` vs `v35`, `+0.000030` vs `v32`, `+0.000164` vs `wide_lm_stack_nested`).
   - **HEB Posterior 5-Fold OOF ROC AUC (`shrink_eb = 0.13`):** **`0.953376`** (`+0.000026` vs `v35`, `+0.000064` vs `v32`, `+0.000810` vs `wide_lm_stack_nested`).
   - **Private LB (240k) Simulated Win Rate:** **`100.0%` vs `wide_lm_stack_nested`** and **`91.0%` vs `v32`** (up from `88.0%` in `v35`).
3. **Dual Top-10 Deliverables:**
   - **Track A (Public LB Top-10 Maximizer):** `submissions/submission_loop_v36_public_top10.csv` & `submission.csv` (`sha256: 89dc9c9a3a3989d1b38bf5dd5c988929009830a21f09829504b8fa427777b946`)
   - **Track B (Private LB Top-10 Shakeup-Proof Champion):** `submissions/submission_loop_v36_private_top10.csv` & `submissions/submission_pure_cv_honest_anchor.csv` (`sha256: bd4ae8a6d56961c78fc7920721c7fa83d942b879be9a372842c39424f1f661b8`)
