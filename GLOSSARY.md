# Staff ML Fraud Architecture Glossary

Canonical engineering definitions and terminology for high-throughput tabular fraud detection, competitive Grandmaster ensembling, and executive interview defense.

## Core Metrics & Financial Economics

**ROC-AUC (Receiver Operating Characteristic Area Under Curve)**:
The probability that a randomly chosen fraudulent transaction receives a higher predicted risk score than a randomly chosen legitimate transaction, independent of decision threshold.
_Avoid_: Accuracy, F1-score without specified operating threshold.

**Blast Radius**:
The business cost inflicted on legitimate customers when fraud thresholds trigger false positive declines (cart abandonment, user churn, and support escalation).
_Avoid_: Error margin, false alarm count.

**Chargeback Lag**:
The 30-to-90 day latency window between when an unauthorized transaction occurs and when the issuing bank officially confirms fraud, creating delayed ground-truth labels in production.
_Avoid_: Real-time fraud feedback, instant labels.

## Data Invariants & Leakage Protection

**Out-Of-Fold Prediction**:
An unbiased prediction generated for a training instance exclusively by estimators that did not observe that instance during fitting.
_Avoid_: CV prediction, holdout score, test prediction.

**Zero Transductive Leakage**:
The strict engineering guarantee that no feature statistics (target encodings, scalers, imputers, ECDF distributions) leak information across fold boundaries or from the test set into training.
_Avoid_: Global normalization, full-dataset fitting, data leak, lookahead bias.

**Adversarial Validation**:
A diagnostic binary classification task trained to distinguish training records from test records; an AUC near 0.50 confirms identical marginal distributions, whereas AUC > 0.55 indicates covariate shift.
_Avoid_: Simple train-test drift check, covariate shift test.

**Synthetic Decimal Artifact**:
A target-correlated statistical artifact introduced by synthetic generators (CTGAN/TVAE) detectable via decimal modular frequency analysis ($\chi^2$ screening).
_Avoid_: Noise feature, synthetic bug, generator pattern.

## Modeling & Ensembling

**Multi-Paradigm Consensus**:
Ensembling diverse model architectures with contrasting inductive biases (orthogonal GBDT splits from LightGBM/CatBoost combined with smooth manifold approximations from RealMLP/TabNet).
_Avoid_: Stacking 10 slight variations of the same LightGBM model.

**Nelder-Mead OOF Optimization**:
A simplex-based gradient-free numerical optimization algorithm that tunes ensemble blending weights directly on out-of-fold validation predictions without risk of gradient overshoot.
_Avoid_: Simple average, grid search.

**Trust-Region Boundary Projection**:
Bounding model updates within an allowable statistical distance ($\rho > 0.999$, $\alpha \le 0.03$) from a verified baseline anchor to maximize upside while guaranteeing zero catastrophic shakeup.
_Avoid_: Blind public leaderboard chasing.

**Boundary Probability Calibration**:
A post-processing transformation adjusting predicted fraud probabilities around decision boundaries using in-fold empirical Bayes smoothing and Platt scaling.
_Avoid_: Probability scaling, uncalibrated scaling.
