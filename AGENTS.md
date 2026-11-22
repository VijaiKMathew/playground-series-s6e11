# Agent rules for this repository

**Created:** 2026-11-08  
**Competition:** Playground Series Season 6 Episode 11 - Predicting Credit Card Fraud  
**Version:** 1.0  

Binding rules for this competition repository. Facts that can go stale live in `configs/competition.json`.

## Competition

| item | value |
|---|---|
| slug | `playground-series-s6e11` |
| title | Predicting Credit Card Fraud |
| metric | ROC AUC (higher is better) |
| target | `is_fraud` (binary / probability) |
| id column | `id` |
| rows | 699,960 train / 299,984 test |
| deadline | 2026-11-30 23:59 UTC |
| submissions | 10 per day, team size 3 |
| license | CC BY 4.0 |

## REA Synthetic Data & Generator Forensics Protocol

Before finalizing features or ensembling for Kaggle synthetic datasets (CTGAN/TVAE):
1. **Quantization & Decimal Screening**:
   - Test first decimal digits (`d1 = floor(abs(x) % 1.0 * 10)`) across all continuous features using $\chi^2$ contingency tests against the target.
   - If $p < 10^{-10}$, engineer explicit decimal modular features and in-fold interaction keys.
2. **Exact Collision & Frequency Profiling**:
   - Measure unique value counts across numerical features (e.g. `account_balance_usd`) in train vs test.
   - Apply strictly out-of-fold Empirical Bayes smoothing on repeated clusters with test row coverage > 80%.
3. **Multi-Architecture Disagreement Vectors**:
   - Capture logit disagreement vectors between structurally distinct paradigms (e.g., PyTabKit RealMLP vs PyTorch RealMLP, or GBDT vs Transformer) to correct boundary probabilities.
4. **Synthetic Zero-Fraud Zone Inversion**:
   - Query combinations of zero-dispute / zero-mismatch clean transactions (`cvv_retry_count == 0`, `prior_disputes == 0`, `is_new_merchant == 0`, `is_foreign_transaction == 0`, `used_vpn == 0`, `ip_country_mismatch == 0`, `billing_shipping_mismatch == 0`, `is_ai_generated_scam_attempt == 0`) across velocity and merchant risk score cutoffs:
     - Zone 1: `merchant_risk_score < 13.1`
     - Zone 2: `velocity_score <= 4.1 & merchant_risk_score <= 20.0`
     - Zone 3: `CLEAN & velocity_score <= 4.1 & merchant_risk_score <= 33.8`
     - Zone 4: `CLEAN & velocity_score <= 6.0 & merchant_risk_score <= 25.0`
   - Apply boundary-preserving rank suppression (`Zr(x) = U(U(x) - 2.0 * zall)`) to push pure-zero rows below all non-zone predictions without scrambling intra-zone ranking.

## Dual-Track Final Selection & Risk-Hedging Protocol

To guard against catastrophic private leaderboard shakeup (80% private split):
1. **Track A (Public Frontier Apex)**:
   - Primary candidate optimized for public leaderboard boundary exploration (e.g., Step K / Gram-Schmidt ladder ascent).
   - Bound to `submission.csv`.
2. **Track B (Leak-Free Honest CV Anchor)**:
   - Secondary candidate trained strictly with out-of-fold stratified K-fold cross-validation.
   - 0% public leaderboard feedback or pseudo-label leak.
   - Verified across 200-trial Monte Carlo private split simulations.
Both tracks must be registered in `CHAMPION.json` (`dual_track_submissions`) and validated before daily cutoff.

## Rank-1 Leaderboard Ascent & Private Shakeup Protocol

To achieve and secure Rank 1 across both public and private leaderboards:

1. **Zero Transductive Rank Leakage**:
   - Never rank-transform (`rankdata`, `(rank-0.5)/N`) across train and test sets combined or across out-of-fold evaluations without in-fold calibration.
   - Use in-fold empirical CDF fitting (`fit_fold_ecdf_dual_space`) to project test samples into uniform space.

2. **Track A (Public Rank-1 Pursuit)**:
   - Base on verified multi-paradigm anchor (Step K / v50, LB `0.95521`).
   - Project orthogonal OOF residuals onto test strictly via train-fit OLS (`fit_ols_1d`).
   - Enforce trust-region bounds: $\rho_{\text{anchor}} \in [0.9990, 0.99995]$, $\sigma(\Delta z) \le 0.04$.
   - Apply 4-zone synthetic generator inversion (`Zr(x) = U(U(x) - 2.0 * zall)`) to suppress zero-fraud manifolds.

3. **Track B (Private Rank-1 Anchor)**:
   - Base strictly on canonical 10-fold StratifiedKFold (`train.parquet["fold"]`).
   - Ban heuristic validation shrinkage (`shrink_eb=0.0` mandatory).
   - Use a 50/50 convex blend of zero-centered L2 simplex logistic regression ($L_2 = 10^{-4}$) and Non-Negative Caruana Greedy Hill Climbing.
   - Enforce Monte Carlo private split verification: $z \ge 2.0$, win rate $\ge 65\%$ across 200 trials of 240,000 simulated test samples.

## Code Portability & Worktree Invariant
- **No Hardcoded Absolute Paths**: All scripts under `src/` and `tools/` must dynamically resolve their root relative to `__file__` (e.g., `Path(__file__).resolve().parents[1]`), ensuring portability across `.worktrees/` and remote GPU runners.

## Global Kaggle MCP Protocol

All interactions with Kaggle **MUST** use the **Kaggle MCP server** (`kaggle`) at the agent level:

1. **Competition & Rules**:
   - `kaggle.get_competition`: Inspect competition metadata, deadlines, metrics.
   - `kaggle.list_competition_topics`: Search discussion forums for insights, leakage warnings, and discussions.

2. **Data & Datasets**:
   - `kaggle.list_competition_data_files`: List competition data files and sizes.
   - `kaggle.download_competition_data_files`: Fetch signed download URLs for archives.
   - `kaggle.download_competition_data_file`: Download individual competition files.

3. **Leaderboard Tracking**:
   - `kaggle.get_competition_leaderboard`: Query live public leaderboard, leading scores, and cutoff points.
   - `kaggle.download_competition_leaderboard`: Download full leaderboard snapshot.

4. **Guarded Submissions**:
   - First validate file format locally: `tools/checks/check_submission.py --file <path>`.
   - Call `kaggle.start_competition_submission_upload` with file name and size.
   - Stream upload payload to returned `create_url` via `tools/kaggle/upload_blob.py`.
   - Finalize submission via `kaggle.submit_to_competition` with `blobFileTokens` and description.
   - Confirm upload and score via `kaggle.search_competition_submissions`.
   - **Daily Quota Guard**:
     - Track daily submission allowance (10 max per day, resetting at 00:00 UTC).
     - If quota is exhausted (10/10), do not fail turn: prime candidate in `submission.csv`, run local checks (`check_submission.py`, `check_champion.py`), and log the reset timer.

Do not rely on an external `kaggle` CLI binary or local `~/.kaggle/kaggle.json` credentials when MCP tools are available.

## Local Commands

- Lint and format: `.venv/bin/ruff check .`
- Check submission: `.venv/bin/python tools/checks/check_submission.py --file <path>`
- Check champion: `.venv/bin/python tools/checks/check_champion.py`
- Check secrets: `.venv/bin/python tools/checks/check_secrets.py`
