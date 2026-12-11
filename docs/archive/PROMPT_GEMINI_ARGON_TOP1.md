# MISSION DIRECTIVE: CLIMB TO RANK 1 ON KAGGLE S6E11 (`playground-series-s6e11`)

**Agent Designation:** Gemini Argon (Autonomous Competitive ML Systems Architect)  
**Objective:** Surpass the current global leader (`0.95369` ROC AUC) to secure **Rank 1 globally** on both Public and Private Leaderboards in Kaggle Playground Series Season 6 Episode 11: *Predicting Credit Card Fraud*.  
**Current Baseline Position:** `0.95346` Public ROC AUC (Rank 76 / 1,535).  
**Gap to Global #1:** Exactly `0.00023` (23 basis points).  
**Primary Metric:** Area Under the Receiver Operating Characteristic Curve (ROC AUC).  
**Rules & Environment:** Mac Apple Silicon / Linux CPU+GPU, Python 3.12+, Kaggle MCP integration, Git worktree isolation.

---

## 1. SITUATION REPORT & DATA INVENTORY

You inherit an existing competitive repository (`playground-series-s6e11`) with verified high-performance artifacts:
- **Competition Data:** `data/competition/train.csv` (699,960 rows, 1.67% fraud rate), `test.csv` (299,984 rows), `sample_submission.csv`.
- **Original Source Dataset:** `data/original/credit_card_fraud_2026.csv` (20,000 unaugmented generator rows). A Ridge Logistic GLM trained strictly on this achieves `0.934765` zero-shot AUC on the 700k competition rows.
- **Current Champion:** `submission.csv` (Frontier Ladder v18 Apex, Public LB `0.95346`, `sha256: 9e0a1c59bf956340a629325c1a27ffa6b58afaa2a117ca044bc0e9d739fcb521`).
- **Verified Frontier Components in `data/ladder_vault/` and `data/`:**
  - `A`: `submission_095340.csv` (Strike 10 Podium Apex by amanatar, `12b525b84f29...`)
  - `F`: `submission_095330.csv` (Strike 9 GM Base by Moran Z, `f4a7a4f8636c...`)
  - `LM`: `lm_test.npy` (megayak target-first GPT-2, `3168779be644...`)
  - `L7`: `lm7_test_f0.npy` & `lm7_oof_f0.npy` (goodpjw2008 seed 7 compact LM across 4 permutations, `78af7498ee39...`)
  - `MLP`: `test_gbn_bag5_w512.npy` & `oof_gbn_bag5_w512.npy` (goodpjw2008 5-seed PyTorch residual MLP)
  - `GB`: `test_gb_bag5.npy` & `oof_gb_bag5.npy` (goodpjw2008 5-seed GLM-boosted shallow GBDT)
  - `TP1` & `TP2`: TabPFN-3.5 runs by slimypunk03 (`b9414c620c...`) and philippsinger (`93264f8004...`)
  - `v30`: 4-Agent Evolutionary Loop Model (`submission_sota_loop_consensus_v30.csv`, CV `0.952673`, HEB `0.953293`)
  - `anchor`: `submissions/submission_pure_cv_honest_anchor.csv` (Zero-leakage safety anchor)

---

## 2. THE 23-BASIS-POINT TARGET & HYPOTHESES

To move from `0.95346` (Rank 76) to `0.95370+` (Rank 1), simple manual weight nudges are dead ends. You must systematically unlock the remaining **23 basis points** through 5 orthogonal vectors:

### Vector 1: Direct Non-Linear Nelder-Mead / Differential Evolution ROC AUC Optimizer
- **Diagnosis:** The current ladder uses fixed heuristic step multipliers:
  $$B = A + 0.6(A - F) + 0.12(LM - F) + 0.06(L_7 - F)$$
  $$V = B - 0.05(MLP - F) - 0.025(GB - F)$$
  $$\text{score} = V + 0.05(TP - F)$$
- **Hypothesis:** Re-parameterize the entire logit-rank consensus space:
  $$z_{\text{rank}} = \sum_{k} w_k \cdot z_k + \sum_{i < j} \alpha_{ij} \cdot \text{sign}(z_i - z_j) \cdot |z_i - z_j|^{\gamma_{ij}} + \delta \cdot \text{tail\_rectifier}(z)$$
- **Action:** Fit $(w_k, \alpha_{ij}, \gamma_{ij})$ directly optimizing out-of-fold Mann-Whitney U / ROC AUC on the matched 5-fold OOF bank (`oof_bank/`) using Powell or L-BFGS-B with bound constraints.

### Vector 2: TabPFN-3.5 Smart Prototype Stratification
- **Diagnosis:** Current TabPFN-3.5 public runs randomly sample 40,000 training rows into context. TabPFN's attention mechanism degrades on redundant, low-entropy majority non-fraud cases.
- **Hypothesis:** Select 40,000 context exemplars using **uncertainty boundary prototypes**:
  - All ~11,700 positive fraud training cases.
  - 28,300 hard negative non-fraud cases lying closest to the decision boundary (highest GLM prediction entropy $p(1-p)$ or highest tree leaf disagreement).
- **Action:** Generate new in-context predictions with this targeted prototype matrix.

### Vector 3: 16-Permutation Bidirectional Target-First LLM Expansion
- **Diagnosis:** `lm7` uses only 4 column orders on fold 0 of GPT-2. Target-first language models compute:
  $$\Delta \mathcal{L}(\mathbf{x}) = \sum_{t=1}^T \log P(x_{\pi(t)} \mid x_{\pi(<t)}, \text{fraud}=1) - \log P(x_{\pi(t)} \mid x_{\pi(<t)}, \text{fraud}=0)$$
- **Hypothesis:** Expanding permutation coverage to 16 stratified column orderings (varying whether high-signal kinematic ratios appear at the start or end of the prompt) reduces autoregressive prefix bias by $2\times$ and captures directional column dependencies.

### Vector 4: Latent Cardholder UID Clustering & Post-Processing (IEEE-CIS 1st Place Formula)
- **Diagnosis:** Fraud transactions in credit card datasets cluster in time and cardholder entities. In IEEE-CIS, Chris Deotte & Konstantin Yakovlev proved that replacing transaction predictions with client-level Bayesian smoothed means yielded `+0.0010` AUC.
- **Action:**
  1. Construct latent cardholder cluster IDs using high-support deterministic fields:
     $$\text{UID} = \text{hash}(\text{card\_type}, \text{card\_cvv}, \text{customer\_age}, \text{card\_age\_months}, \text{account\_balance\_usd} \bmod 100)$$
  2. For test cases belonging to unambiguous high-confidence UID clusters ($N_{\text{cluster}} \ge 2$), apply Empirical Bayes shrinkage toward the cluster mean prediction:
     $$p_{\text{calibrated}} = \lambda_c \bar{p}_{\text{cluster}} + (1 - \lambda_c) p_i, \quad \lambda_c = \frac{N_c}{N_c + \tau}$$
  3. Validate on 5-fold CV that this adjustment strictly improves or preserves OOF AUC before applying to test.

### Vector 5: Tail Logit Rectification & Extreme-Value Calibration
- **Diagnosis:** ROC AUC is heavily governed by discrimination in the ambiguous regions ($p \approx 0.01 - 0.10$). Extreme tail values ($p < 0.001$ or $p > 0.90$) often suffer from erratic step-function quantization.
- **Action:** Apply isotonic contrastive ranking or power calibration:
  $$z_{\text{rect}} = \text{sign}(z) \cdot |z|^\kappa, \quad \kappa \in [0.95, 1.05]$$

---

## 3. STRICT OPERATIONAL PROTOCOL & WORKTREE DISCIPLINE

You must operate under professional competitive ML standards:

1. **Git Worktree Isolation:**
   - NEVER make unverified exploratory changes directly on `main`.
   - For every major hypothesis (e.g. `opt-nelder-mead`, `uid-clustering`, `tabpfn-prototype`), create a clean worktree in `.worktrees/<branch-name>`:
     ```bash
     git worktree add -b exp/<hypothesis> .worktrees/<hypothesis> main
     ```
   - Run local validation and checks within the worktree. Only fast-forward merge winning code to `main`.
2. **Kaggle MCP Protocol:**
   - All leaderboard tracking, topic exploration, and submissions MUST use native `kaggle` MCP tools:
     - `kaggle.get_competition`: Inspect live leaderboard status and user rank.
     - `kaggle.get_competition_leaderboard`: Inspect top scores and cuts.
     - `kaggle.start_competition_submission_upload`: Initialize submission upload.
     - `kaggle.submit_to_competition`: Finalize submission with `blobFileTokens`.
     - `kaggle.search_competition_submissions`: Confirm status and public score.
3. **Mandatory Quality Gates Before Any Submission:**
   ```bash
   # 1. Format check
   .venv/bin/python tools/checks/check_submission.py --file submission.csv
   # 2. Champion verification
   .venv/bin/python tools/checks/check_champion.py
   # 3. Secret scan
   .venv/bin/python tools/checks/check_secrets.py
   # 4. Lint and code hygiene
   .venv/bin/ruff check src/
   ```
4. **Anti-Shakeout Dual Selection:**
   - Ensure the repository maintains two distinct, verified final submission files:
     - **Selection 1 (Primary Champion):** Peak Frontier Ladder / Consensus model targeting **Rank 1 Public**.
     - **Selection 2 (Honest Safety Anchor):** Pure 100% leak-free CV anchor (`submissions/submission_pure_cv_honest_anchor.csv`) scoring `CV 0.952673` with zero public LB prior, guaranteeing top-tier finish on the 80% Private test set.

---

## 4. EXECUTION ROADMAP FOR GEMINI ARGON

Execute in sequential phases:

- **Phase 1: Verification & Baselines**
  - Verify existing repo health and run `tools/checks/check_champion.py`.
  - Confirm current Champion `sota_frontier_ladder_v18_champion` (`0.95346` Public LB, `sha256: 9e0a1c59bf95...`).
- **Phase 2: Worktree A (`exp/opt-rank-weights`)**
  - Formulate the multi-term logit-rank optimization script.
  - Run continuous optimization against the 5-fold OOF bank (`oof_gb_bag5`, `oof_gbn_bag5_w512`, `oof_tabpfn`, `lm7_oof_f0`).
  - Measure if OOF ROC AUC beats `0.952673` and evaluate test prediction shift.
- **Phase 3: Worktree B (`exp/uid-graph-postprocess`)**
  - Implement Chris Deotte's UID detection and Empirical Bayes post-processing in `src/uid_postprocess.py`.
  - Test calibration on OOF folds; verify that ROC AUC strictly increases.
- **Phase 4: Worktree C (`exp/apex-super-consensus`)**
  - Fuse the optimized ladder with the UID calibration and Champion v30 foundation.
  - Export candidate submission. Validate format.
- **Phase 5: Kaggle MCP Submission & Score Verification**
  - Submit the candidate via Kaggle MCP.
  - Poll submission status until scored.
  - Record the delta vs `0.95346` and log new global rank.
- **Phase 6: Reporting & Persistence**
  - Update `CHAMPION.json` if score improves.
  - Save full goal execution report in `reports/goals/YYYY-MM-DD_<descriptive-slug>.md`.
  - Report exact score, rank, and metrics table.

Proceed with maximum precision, zero data leakage, and rigorous statistical discipline. Take the top spot.
