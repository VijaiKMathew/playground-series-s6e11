# Agent Operating Architecture: Playground Series s6e11: Credit Card Fraud Detection

**Domain:** `playground-series-s6e11 (High-throughput tabular classification)`  
**Primary Metric:** ROC-AUC with zero transductive target leakage  
**Performance Target:** Top 1% leaderboard consensus (ROC-AUC > 0.955)  

---

## ⚡ Tier 1: In-File Execution Steps (Ordered Sequence)

1. **Environment Setup & Synchronization**:
   ```bash
   uv sync
   ```
   *Completion Criterion*: Environment resolves with zero dependency conflicts.

2. **Validation & Local Benchmarking**:
   ```bash
   uv run python src/train.py --config configs/baseline.yaml
   ```
   *Completion Criterion*: Benchmark executes with clean pass signals and reproducible metrics logged.

3. **Pre-Commit Quality Gate**:
   - Verify zero secrets in staged diffs.
   - Verify zero untracked data files > 25MB before commit.
   - Run local linting / formatting checks:
     ```bash
     .git/hooks/pre-commit
     ```
   *Completion Criterion*: Pre-commit hook exits with code 0.

4. **Submission Bundle Verification (When Applicable)**:
   ```bash
   uv run python tools/evaluate_oof.py
   ```
   *Completion Criterion*: Bundle verified against competition schema with zero warnings.

---

## 🛡️ Tier 2: In-File Reference & Hard Invariants

* **Safety Guardrails**: Dangerous git operations (`git push`, `git reset --hard`, `git clean -f`, `git branch -D`, `git checkout .`) are intercepted by `.claude/hooks/block-dangerous-git.sh`. Use standard branch workflows and pull requests.
* **Zero transductive leakage**:  All target encodings, scalers, and imputers fit strictly inside CV folds
* **Adversarial validation gate**:  Train vs test divergence monitored (AUC < 0.52)
* **Multi-family consensus**:  LightGBM + CatBoost + XGBoost + RealMLP out-of-fold blending
* **Deterministic reproducibility**:  Fixed seeds across all stochastic estimators

---

## 📌 Tier 3: Disclosed Context Pointers

* **Architecture Decision Records**: Consult [`docs/adr/`](docs/adr/) for accepted architectural decisions and rationale.
* **Competition Configurations**: Consult [`configs/`](configs/) for authoritative schema definitions, hyperparameters, and budget ceilings.
* **Credentials & Secrets**: Consult [`CREDENTIALS_AUDIT.md`](CREDENTIALS_AUDIT.md) for environment variable contracts. Never hardcode keys.
* **Git Guardrails**: Intercept rules located in [`.claude/hooks/block-dangerous-git.sh`](.claude/hooks/block-dangerous-git.sh).
* **Synthetic Dataset Traps & Exploits**: Consult [`docs/research/SYNTHETIC_DATASET_TRAPS_AND_SOLUTIONS.md`](docs/research/SYNTHETIC_DATASET_TRAPS_AND_SOLUTIONS.md) for CTGAN dead-zone suppression and decimal feature engineering.
* **LLM Agent Anti-Patterns**: Consult [`docs/research/LLM_AGENT_FATAL_MISTAKES_IN_KAGGLE.md`](docs/research/LLM_AGENT_FATAL_MISTAKES_IN_KAGGLE.md) to prevent collinear pseudo-ensembles and transductive leakage.
* **Anti-Slop CI Gatekeeper**: Consult [`.github/workflows/anti-slop.yml`](.github/workflows/anti-slop.yml) and run `python tools/anti_slop_audit.py --all` before publishing or merging.
