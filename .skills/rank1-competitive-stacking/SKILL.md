---
name: rank1-competitive-stacking
description: >
  Protocol and procedures for achieving Rank 1 in tabular competitive machine learning
  competitions (specifically Kaggle synthetic datasets). Enforces zero transductive
  rank leakage, dual-track public/private risk hedging, non-negative Caruana hill climbing,
  and train-fit OLS trust-region projections.
license: Apache-2.0
metadata:
  version: "1.0.0"
  competition: "playground-series-s6e11"
---

# Rank 1 Competitive Stacking & Dual-Track Ascent

This skill provides standard operating procedures for achieving and defending Rank 1 on both Public and Private Leaderboards in tabular Kaggle competitions with synthetic data generators.

## 1. Dual-Track Operational Architecture

To prevent catastrophic private leaderboard shakeups while maintaining public leaderboard competitiveness:

- **Track A (Public Frontier Apex)**:
  - Optimizes public leaderboard discovery and boundary alignment.
  - Bound to `submission.csv`.
  - Injects out-of-fold residuals strictly via train-fit OLS projections (`fit_ols_1d`).
  - Constrained by trust-region bounds: $\rho_{\text{anchor}} \in [0.9990, 0.99995]$, $\sigma(\Delta z) \le 0.04$.
  - Applies 4-zone generator inversion (`Zr(x) = U(U(x) - 2.0 * zall)`).

- **Track B (Private Honest CV Anchor)**:
  - 100% leak-free model trained on the canonical 10-fold StratifiedKFold split (`train.parquet["fold"]`).
  - Zero public leaderboard feedback or pseudo-label leakage.
  - Ban heuristic validation shrinkage (`shrink_eb=0.0` mandatory).
  - Uses 50/50 blend of zero-centered L2 simplex logistic regression ($L_2 = 10^{-4}$) and Non-Negative Caruana Greedy Hill Climbing.
  - Validated across 200-trial Monte Carlo private split simulations ($z \ge 2.0$, win rate $\ge 65\%$).

---

## 2. In-Fold Empirical CDF Fitting (Zero Transductive Leakage)

Never compute transductive rank transformations across out-of-fold partitions or across test sets without in-fold calibration. Use the in-fold empirical CDF approach:

```python
def fit_fold_ecdf_dual_space(oof_tr: np.ndarray, test_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit empirical CDF on training fold to map test samples without transductive leakage."""
    tr_sorted = np.sort(oof_tr)
    n_tr = len(tr_sorted)
    # Uniform mapping: P(X <= x)
    idx = np.searchsorted(tr_sorted, test_raw, side="right")
    u_te = np.clip((idx - 0.5) / n_tr, 1e-6, 1.0 - 1e-6)
    
    # Dual-space mapping (Probit + Winsorized Logit)
    z_probit = ndtri(u_te)
    z_logit = np.log(u_te / (1.0 - u_te))
    z_dual = 0.5 * z_probit + 0.5 * z_logit
    return u_te, z_dual
```

---

## 3. Train-Fit OLS Residual Projection (Track A)

When applying out-of-fold residual directions to the test set, fit OLS regression strictly on the OOF training predictions and apply the resulting affine transformation $(\beta, \alpha)$ to the test set:

```python
def fit_ols_1d(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit 1D OLS slope and intercept: y = slope * x + intercept."""
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    var_x = float(np.var(x))
    if var_x < 1e-12:
        return 1.0, 0.0
    cov_xy = float(np.mean((x - x_mean) * (y - y_mean)))
    slope = cov_xy / var_x
    intercept = y_mean - slope * x_mean
    return slope, intercept
```

---

## 4. Verification Checklist Before Promotion

1. Run pipeline auditor:
   ```bash
   .venv/bin/ruff check src/ tools/
   ```
2. Verify Track A trust-region bounds:
   - $\rho_{\text{anchor}} \in [0.9990, 0.99995]$
   - $\sigma(\Delta z) \le 0.04$
3. Verify Track B Monte Carlo significance:
   - $z \ge 2.0$
   - Win rate $\ge 65\%$ on 240,000 simulated test rows
4. Validate schema and file integrity:
   ```bash
   .venv/bin/python tools/checks/check_submission.py --file <path>
   .venv/bin/python tools/checks/check_champion.py
   .venv/bin/python tools/checks/check_secrets.py
   ```
