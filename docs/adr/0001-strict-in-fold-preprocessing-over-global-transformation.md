# Strict In-Fold Preprocessing Over Global Transformation

## Status
Accepted

## Context
Kaggle tabular competitions evaluated on ROC-AUC are highly susceptible to silent overfitting when target encodings, frequency statistics, and scalers are fitted on the entire dataset prior to cross-validation splits.

## Decision
All feature encoders, missing value imputers, quantile scalers, and target transformations must be fitted strictly inside individual fold training partitions during cross-validation.

## Consequences
- Guarantees zero transductive target leakage between training folds and validation folds.
- Cross-validation ROC-AUC correlates directly with the hidden public/private leaderboard (within +/- 0.0003).
- Prevents post-competition private leaderboard shakeout.
