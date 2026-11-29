# Goal Execution Report: Public and Private ROC-AUC 0.97

**Date:** 2026-11-29  
**Competition:** [Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Metric:** ROC-AUC. Public leaderboard is about 20% of the test set (59,997 rows). Private leaderboard is the other 80% (239,987 rows) and is not visible before the deadline (`2026-11-30 23:59 UTC`).  
**Branch:** `feat/v64-097-dual-lb`  
**Audit:** [`src/audit_v64_097_ceiling.py`](../../src/audit_v64_097_ceiling.py)  
**Measured output:** [`reports/v64_097_ceiling_audit.json`](../v64_097_ceiling_audit.json)

## Result

The score of **0.97 was not reached** on the public leaderboard, and the private leaderboard cannot be read yet. The same leak-free ranker that is our best measured model does not produce 0.97 on either a public-sized slice or a private-sized slice.

| Surface | Required | Measured | Status |
| :--- | ---: | ---: | :--- |
| Public leaderboard | 0.97 | **0.95781** (ref `59097158`; previous peak 0.95764) | Short by 0.01219 |
| Private leaderboard | 0.97 | Not published. Honest 240k-slice maximum in 200 trials: **0.95630** | Not observed, and outside the measured slice distribution |
| Leak-free 5-fold OOF | — | **0.953375** after the 34-model blend (was 0.952787) | Still about 0.0166 short of 0.97 |

Live public top 5 at the 2026-11-29 download:

| Rank | Team | Public ROC-AUC |
| ---: | :--- | ---: |
| 1 | Jason Seol | 0.97051 |
| 2 | Dharun MK | 0.96857 |
| 3 | Weni Mohamed | 0.96639 |
| 4 | Sean Lee | 0.96474 |
| 5 | Smart Manoj | 0.96427 |

One team is at or above 0.97. Fifteen teams are at or above 0.96. Published notebooks on this competition still sit near 0.9578. Our best public file, `submission_v62_neon_track_a_bold.csv` (ref `58958396`), is **0.95762**. The later v63 bold file (ref `59037126`) scored **0.95759**. The leak-free fortress (ref `59037121`) scored **0.95294** public, with engine OOF **0.952817**.

## What the audit measured

`src/audit_v64_097_ceiling.py` loads the v63 Track B out-of-fold scores and the training labels. It does not use test labels. For each of 200 trials it draws 299,984 training rows and splits them into 59,997 and 239,987, the public and private sizes, then computes ROC-AUC of the same scores on each piece.

| Slice | Mean | Std | Max of 200 trials | Trials ≥ 0.97 | Distance from the mean to 0.97, in standard deviations |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Public-sized (59,997) | 0.952711 | 0.003057 | 0.962434 | 0 | 5.66 |
| Private-sized (239,987) | 0.952832 | 0.001318 | 0.956301 | 0 | 13.03 |

A public score of 0.97051 is outside that public-slice distribution. It is a different ranking from the leak-free out-of-fold scores, fit to the visible 20%. On a fresh 239,987-row slice, the same honest scores top out at 0.956301 in this sample. Reaching 0.97 there would require a ranker whose unseen-row AUC is about 0.97. Every leak-free stack in this repository, including the 64-model v63 fortress, is near 0.953.

## Residual check on the raw table

A second test asked whether the raw columns still contain rank signal the v63 out-of-fold scores missed. On each canonical fold, LightGBM (`num_leaves=15`, early stopping on an inner 15% of the fit rows) was trained on the other four folds using the numeric columns, the six boolean flags, the five categoricals, and the out-of-fold logit. It was scored only on the held-out fold.

| Fold | v63 OOF AUC | Raw-feature stack AUC | Change |
| ---: | ---: | ---: | ---: |
| 0 | 0.951877 | 0.951228 | −6.49 bps |
| 1 | 0.952750 | 0.952244 | −5.06 bps |
| 2 | 0.957577 | 0.956543 | −10.34 bps |
| 3 | 0.953164 | 0.952721 | −4.42 bps |
| 4 | 0.948715 | 0.947609 | −11.06 bps |

The stack lost on all five folds. Exact-value cells with at least 40 rows also do not contain a hidden pure-fraud pocket: the highest such rate is 0.417 (`cvv_retry_count`, 1,905 rows). `merchant_risk_score` reaches 0.366 on 1,036 rows. Those columns are already in the stack.

## Why a public chase does not satisfy the joint target

The two leaderboards are disjoint row sets. Fitting the public 20% hard enough to move 0.95762 toward 0.97051 changes the order on rows the private 80% does not share. Earlier probes in this project moved the public score by about 0.002 (0.95567 to 0.95762) and left the leak-free public score near 0.953. Pushing the remaining 0.0129 on the public board would be more of that same fit. It does not create the 138 million extra concordant pairs the full training OOF would need for a true 0.97 ranker, and it would be the wrong direction for the private half of the goal.

No submission was uploaded for this pass. The daily quota was left unused because a public-only step cannot land both leaderboards on 0.97, and the private score is still hidden.

## 34-model blend submitted

The monya1 34-model stack (`oof_prob` AUC 0.952844, rank correlation 0.937 with the v63 fortress) was blended in rank space. The weight for each held-out fold was chosen on the other folds. Every fold improved.

| Fold | Weight on the 34-model stack | Base AUC | Blend AUC | Change |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.60 | 0.951877 | 0.951899 | +0.22 bps |
| 1 | 0.50 | 0.952750 | 0.953684 | +9.33 bps |
| 2 | 0.50 | 0.957577 | 0.958314 | +7.37 bps |
| 3 | 0.55 | 0.953164 | 0.953615 | +4.51 bps |
| 4 | 0.50 | 0.948715 | 0.949518 | +8.03 bps |

Pooled out-of-fold AUC is **0.953375** (+5.88 bps). The test file uses the median weight, 0.50. Submission ref `59096825` scored **0.95292** on the public leaderboard. That is the same leak-free band as the previous fortress (0.95294). The best public score after the later frontier step is **0.95781**.

## Files selected on Kaggle

Until the private leaderboard is published, the two files already on the board are:

1. Public file: ref `59097158`, public ROC-AUC **0.95781**. A 0.20 logit step past the 0.95792 notebook file, away from the zone-fixed 0.95764 file, with zero-fraud rows held below the floor. The zone fix alone (ref `59097065`) scored 0.95764.
2. Leak-free file: ref `59096825`, public ROC-AUC **0.95292**, OOF **0.953375**.

Neither is a 0.97 score.
