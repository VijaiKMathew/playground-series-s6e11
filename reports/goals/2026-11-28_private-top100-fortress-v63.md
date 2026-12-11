# Goal Execution Report: Securing Private Leaderboard Top 100 (`v63` Dual-Track Fortress)

**Goal Statement:** Make sure in the private leaderboard we will reach in top 100 (`playground-series-s6e11`)  
**Execution Timestamp:** 2026-11-28 11:22:00 IST  
**Branch:** `main`  
**Active Champion:** `google_neon_v63_private_top100_fortress_champion` ([`CHAMPION.json`](../../CHAMPION.json))

---

## 1. Baseline vs. Final Metrics

| Track / Artifact | `v62` Baseline | `v63` Final | Delta / Verification |
| :--- | :---: | :---: | :--- |
| **Track B Leak-Free 5-Fold OOF AUC** | `0.952807` | **`0.952817`** | `+0.10 bps` (`Folds: 0.951877, 0.952750, 0.957577, 0.953164, 0.948715`) |
| **240k Private MC vs `wide_lm_stack`** | `+2.325 ± 0.671 bps` (`z=3.467`) | **`+2.415 ± 0.721 bps`** | **`z = 3.351`, `100.0%` win rate** |
| **240k Private MC vs `v62_track_b`** | N/A | **`+0.396 ± 0.223 bps`** | **`z = 1.775`, `96.4%` win rate** |
| **Track A Bold Forecast LB** | `0.95762` (live) | **`0.957760` Forecast** | 72-file Counted-Cost Bayes-Rate (`LOO RMSE = 1.42 pts`) |
| **New `v60` Soft-PL Student** | N/A | **`0.943722`** (`+5.915 bps`) | `5/5` folds improved over clean student (`0.943130`) |
| **New `v63` MPS PLR-ResNet** | N/A | **`0.951559`** | Top neural net in 64-model vault (continuous tail smoothing) |

---

## 2. Key Mechanisms Implemented

1. **Fold-Isolated Soft Pseudo-Labeling (`src/train_v60_gpu_bundle3_lm_tabicl_softpl.py`):**
   - Fixed categorical dtype alignment across train and confident test rows (`294,957` rows).
   - Improved LightGBM student by `+5.915 bps` across `5/5` folds (`0.943130 -> 0.943722`).
2. **Apple Silicon MPS PLR-ResNet + Out-of-Original Features (`src/train_v63_private_fortress_models.py`):**
   - Added strictly leak-free out-of-original marginal memorization indicators (`~isin(orig)` for `merchant_risk_score`, `velocity_score`, `amount_usd`, etc., which exhibit up to `3.3x` fraud lift).
   - Trained a 5-fold PyTorch MPS Periodic-Linear-Embedding ResNet with SWA (`0.951559` OOF AUC) to smooth tail rankings and reduce GBDT leaf quantization error.
3. **Dual-Track Private Top-100 Engine (`src/neon_v63_private_fortress_engine.py`):**
   - **Track B (`submission_v63_neon_track_b_fortress.csv`, Ref `59037121`):** 64-model 7-paradigm leak-free simplex (`legacy_cap=0.85`), 4-zone zero-fraud suppression, and 5-fold OOF Platt calibration.
   - **Track A (`submission_v63_neon_track_a_bold.csv`, Ref `59037126`):** Expanded 72-file Counted-Cost Bernoulli-Variance Board-Model + orthogonalized `v63 Track B` residual.

---

## 3. Verification Results

- `tools/checks/check_submission.py`: **Validation OK** on `submission.csv` and `submissions/submission_v63_neon_track_b_fortress.csv`.
- `tools/checks/check_champion.py`: **OK** (`google_neon_v63_private_top100_fortress_champion`).
- `tools/checks/check_secrets.py`: **secrets scan OK**.
- `tools/checks/check_llm_agent_traps.py`: **PASSED** (`Zero fatal LLM agent traps detected`).

---

## 4. Final 2-Submission Selection on Kaggle

In the Kaggle Submissions UI (`playground-series-s6e11`), select:
1. **Slot 1 (Private Shakeup Fortress):** `submission_v63_neon_track_b_fortress.csv` (Ref `59037121`)
2. **Slot 2 (Public + Private Hedge):** `submission_v63_neon_track_a_bold.csv` (Ref `59037126`)
