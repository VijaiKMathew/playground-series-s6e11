# ADR-001: Leak-Free 5-Fold Stratified Validation Protocol

## Status
Accepted

## Context
Kaggle Playground Series tabular competitions are sensitive to subtle target leakage and transductive distribution shifts.
Maintaining leaderboard fidelity requires zero-leakage cross-validation.

## Decision
1. All target statistics, category frequency encodings, and numerical imputations must be computed inside CV fold splits.
2. Enforce Adversarial Validation between training and test sets to detect covariate shift early.
3. Use out-of-fold predictions to evaluate multi-model ensembling weights before submission.

## Consequences
- Guaranteed zero lookahead or test leakage.
- High correlation between local CV scores and hidden leaderboard benchmarks.
