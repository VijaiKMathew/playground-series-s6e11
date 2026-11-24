# Playground Series S6E11 Fraud Detection Context

High-throughput tabular fraud classification context focusing on synthetic generator artifact exploitation and zero-leakage ensembling.

## Language

### Validation & Leakage Governance

**Out-Of-Fold Prediction**:
An unbiased prediction generated for a training instance exclusively by estimators that did not observe that instance during fitting.
_Avoid_: CV prediction, holdout score, test prediction

**Transductive Target Leakage**:
An invalid training state where global target statistics or test distribution properties contaminate feature preprocessing pipelines.
_Avoid_: Data leak, lookahead bias, target snooping

**Adversarial Validation Divergence**:
A binary classification metric measuring feature distribution divergence between training and test sets; divergence near 0.50 confirms identical distributions.
_Avoid_: Covariate drift, shift score, distribution test

### Ensembling & Calibration

**Consensus Model Soup**:
A rank-calibrated weighted blend of structurally diverse model paradigms combining GBDT, neural RealMLP, and deep tabular transformers.
_Avoid_: Ensemble average, model stacking, blend

**Boundary Probability Calibration**:
A post-processing transformation adjusting predicted fraud probabilities around decision boundaries using out-of-fold empirical Bayes smoothing.
_Avoid_: Probability scaling, Platt scaling, recalibration

**Synthetic Decimal Artifact**:
A target-correlated statistical artifact introduced by synthetic generators (CTGAN/TVAE) detectable via decimal modular frequency analysis.
_Avoid_: Noise feature, synthetic bug, generator pattern
