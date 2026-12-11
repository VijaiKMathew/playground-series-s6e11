# Project Status: Kaggle Playground Series S6E11 — Credit Card Fraud Detection

> **Status Badge:** 🟢 Top 1% Live (`0.95565`, Rank 26/2,785) · `v59/v60` Dual-Track Swarm Suite Implemented  
> **Last Updated:** 2026-11-25 · **Lead Engineer:** Vijai K. Mathew  
> **Target Domain:** Double-Synthetic Tabular Fraud Classification  
> **Primary Evaluation Metric:** `ROC-AUC`  
> **Strategy Blueprint:** [`reports/goals/2026-11-25_v59-dual-track-top10-loop-swarm-strategy-096502.md`](reports/goals/2026-11-25_v59-dual-track-top10-loop-swarm-strategy-096502.md)

## 📊 Executive Scorecard & Leaderboard Standing

| Track / Artifact | Verified Metric | Live Kaggle Status | Target Tier |
| :--- | :---: | :---: | :--- |
| **Live Verified Peak (`v57` Track A)** | **`0.95565` Public LB** (Ref `#58779113`) | **Rank 26 / 2,785 (Top 0.93%)** | Top 10 Public (`0.9574+` / `0.96502` probing ceiling) |
| **Live Verified Private Anchor (`v57` Track B)** | **`0.952929` Leak-Free 5-Fold OOF** (`0.95285` LB) | Submitted (Ref `#58779216`) | Top 10 Private (`0.9538–0.9546+` OOF / `~0.9545–0.9555+` Private) |
| **`v58` Apex (Superseded before upload)** | `0.952917` OOF (`-0.12 bps` regressed) / `0.95572` proj. | Not submitted (superseded by `v59`) | Replaced by `v59` |
| **`v59/v60` Dual-Track Swarm Suite** | Ready to run locally & on Kaggle GPU | Implemented on `main` | Fixes all 12 audited defects (`F-01`–`F-12`) |

## 🗺️ Implemented Architecture (`v59` CPU + `v60` Bundled GPU)

- **Worker 1 (`src/vault_loader_v59.py`):** Unlocks 100+ on-disk OOFs across 7 orthogonal paradigms with Spearman `rho <= 0.996` collinearity pruning and legacy margin caps (`<= 0.35`).
- **Worker 2 (`src/swarm_loop_v59_track_b_fortress.py`):** Nested 5-fold Probit+Logit Caruana/SLSQP simplex, Regime-Gated L2 Meta-Stacker, 4-zone suppression, OOF logit Platt calibration, and enforced `pipeline_auditor.py` + 240k Private MC gates.
- **Worker 3 (`src/features_v59.py` + `src/train_v60_gpu_bundle{1,2,3}_*.py`):** Wires `src/features.py` + `cKDTree` original-20k manifold features + in-fold digit TE into 3 bundled GPU trainers (GLM-Start GBDT/CatBoost/`XGBRanker`, 40-epoch GPU PLR-ResNet SWA + TabM BatchEnsemble, Target-First BPE LM + fold-isolated Soft Pseudo-Labeling).
- **Worker 4 (`src/swarm_loop_v59_track_a_apex.py`):** Gram-Schmidt orthogonal continuation, 99th-percentile row-move clipping, orthogonalized Track B residual, and local Board-Model Ridge + Rolle Summit step optimizer under strict trust-region bounds.
- **Worker 5 (`src/uid_postprocess_v59_clean.py`):** Strictly fold-isolated UID Newton calibration (`shrink_eb=0.0`) and Wilson 95% UB zero-fraud zone screener.
- **Worker 6 (`src/run_v59_swarm_orchestrator.py` + `harness2/profiles/playground-series-s6e11.json`):** Single-command orchestrator and synced `harness2` profile.

## ⚡ 1-Command Execution & Verification

```bash
# 1. Execute full v59 CPU Dual-Track Swarm & Verification Gates
uv run python src/run_v59_swarm_orchestrator.py

# 2. Run 1-fold preflight checks before launching v60 Kaggle GPU Bundles 1-3
uv run python src/train_v60_gpu_bundle1_glm_gbdt.py --preflight --cpu
uv run python src/train_v60_gpu_bundle2_neural_soup.py --preflight
uv run python src/train_v60_gpu_bundle3_lm_tabicl_softpl.py --preflight
```
