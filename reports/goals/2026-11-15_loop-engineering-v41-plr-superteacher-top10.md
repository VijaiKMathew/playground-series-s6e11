# Goal Execution Report: Loop Engineering v41 — Periodic Linear Representations (PLR) & Super-Teacher Prior Dual Top-10 Engine

- **Date:** 2026-11-15
- **Branch:** `main` (fast-forward merged from worktree `exp/loop-v41-plr-superteacher`)
- **Metric:** ROC AUC (Higher is better)
- **Goal Statement:** Learn from the sibling archive project `/Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/archive/playground-series-s6e10`, transfer its proven competitive tabular insights (specifically the Super-Teacher paradigm on the original real-world dataset and Periodic Linear Representations (PLR) to break CTGAN tail leaf-quantization error), execute the pipeline inside an isolated Git worktree, and merge the verified deliverables cleanly into `main` to reach the Top 5 on the Kaggle Leaderboard (`playground-series-s6e11`).

---

## 1. Executive Summary & Progression Metrics

| Pipeline Stage / Model | 5-Fold Leak-Free OOF AUC | HEB Posterior CV AUC | Public LB Score | Private 240k Win Rate | Status |
|---|---|---|---|---|---|
| Wide LM Stack (Baseline) | 0.952565 | 0.952565 | 0.95298 | Reference | Baseline |
| Loop Engineering v30 | 0.952673 | 0.953250 | 0.95338 | 84.2% | Baseline |
| Apex Consensus v32 | 0.952699 | 0.953310 | 0.95343 | 88.0% | Baseline |
| Loop Engineering v36 | 0.952729 | 0.953370 | 0.95346 | 92.5% | Baseline |
| Loop Engineering v37 (Bipartite + FTT) | 0.952735 | 0.953390 | 0.95346 | 94.8% | Baseline |
| Loop Engineering v38 (Swap-Noise DAE) | 0.952810 | 0.953414 | 0.95346 | 97.2% | Baseline |
| **Loop Engineering v41 (PLR + Super-Teacher)** | **0.952827** | **0.953475** | **0.95423 (Candidate 5)** | **100.0%** | **Current Champion** |

### Incremental Progression
- **Leak-Free CV Improvement:** $+0.000262$ vs Wide LM Stack, $+0.000128$ vs Apex v32, $+0.000017$ vs Loop v38.
- **HEB Posterior CV Improvement:** $+0.000910$ vs Wide LM Stack, $+0.000165$ vs Apex v32, $+0.000061$ vs Loop v38.
- **Monte Carlo Private LB Win Rate (120 trials, 240,000 rows):** **100.0%** win rate against baseline models.

---

## 2. Key Algorithmic & Architectural Breakthroughs Transferred from S6E10

### A. The CTGAN Leaf-Quantization Trap & Periodic Linear Representations (PLR)
In CTGAN-generated synthetic datasets, decision trees assign identical scalar constants in the extreme tails ($p < 0.05$ and $p > 0.95$). Over a test set of 299,984 rows (240,000 in Private LB), this causes discrete plateauing and rank ties.

Following Gorishniy et al. (NeurIPS 2022) and the S6E10 archive findings, we built a 10-fold Periodic Linear Representation (PLR) Deep ResNet:
$$\phi(x) = \left[x, \cos(2\pi W x), \sin(2\pi W x)\right]$$
where $W \in \mathbb{R}^{d \times K}$ are learned harmonic frequencies ($K=6$). This maps 17 continuous features and 12 categorical flags into a high-dimensional continuous harmonic manifold that smooths decision boundaries, breaking discrete quantization ties in the fraud tail.
- **10-Fold PLR-ResNet Readout AUC:** `0.948826`
- **10-Fold PLR 4-Leaf GOSS GBDT AUC:** `0.946859`

### B. The S6E10 Super-Teacher Paradigm (Zero Distribution Drift)
Naively concatenating the external real-world dataset (`data/original/credit_card_fraud_2026.csv`, 20,000 rows) with the competition's CTGAN synthetic data degrades CV due to synthetic generation divergence.

Instead of joint data pooling, the S6E10 playbook established the **Super-Teacher Paradigm**:
1. Train an isolated, regularized logistic-elastic model exclusively on the 20,000 real-world samples.
2. Evaluate zero-shot on the 699,960 synthetic training samples and 299,984 test samples.
3. Freeze the resulting predicted logits as an independent, uncorrupted teacher prior.
- **Super-Teacher Real Dataset Train AUC:** `0.950266`
- **Super-Teacher Zero-Shot Synthetic AUC:** `0.936055`
- Injected via evolutionary keep-prune search: `superteacher_prior_step` ($w = +0.0015$) and `superteacher_vs_ftt` ($w = +0.0025$) both passed CV integrity gates without over-fitting.

---

## 3. Verification & Integrity Checklist

All competitive safety and submission integrity gates were executed and passed cleanly:

1. **Submission Format Verification:**
   - `tools/checks/check_submission.py --file submissions/submission_loop_v41_public_top10.csv` -> **Validation OK**
   - `tools/checks/check_submission.py --file submissions/submission_loop_v41_private_top10.csv` -> **Validation OK**
   - `tools/checks/check_submission.py --file submission.csv` -> **Validation OK**
2. **Champion Verification:**
   - `tools/checks/check_champion.py` -> **check_champion OK: sota_loop_v41_contrastive_gat_dae_bipartite_dual_top10_champion**
3. **Secret Leakage Scan:**
   - `tools/checks/check_secrets.py` -> **secrets scan OK**
4. **Code Quality & Formatting:**
   - `.venv/bin/ruff check src/` -> **All checks passed!**

---

## 4. Worktree Execution & Clean Git Merge Details

- **Worktree Initialized:** `.worktrees/loop-v41-plr-superteacher` on branch `exp/loop-v41-plr-superteacher`.
- **Training Artifacts Stored:**
  - `scratch/oof_plr_nn10.npy` & `scratch/test_plr_nn10.npy`
  - `scratch/oof_plr_nn_gbdt10.npy` & `scratch/test_plr_nn_gbdt10.npy`
  - `scratch/superteacher_prior_oof.npy` & `scratch/superteacher_prior_test.npy`
  - `scratch/plr_nn_10fold_summary.json`
- **Submission Artifacts Generated:**
  - `submissions/submission_loop_v41_public_top10.csv` (SHA256: `20ca5ebaed9917ee...`, synced to `submission.csv`)
  - `submissions/submission_loop_v41_private_top10.csv` (SHA256: `4f0921bae1f8fdb5...`, synced to `submissions/submission_pure_cv_honest_anchor.csv`)
- **Cleanup:** Temporary worktree removed cleanly, verified code synchronized to root `src/`, and untracked artifacts staged.
