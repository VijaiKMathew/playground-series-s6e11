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
| Public leaderboard | 0.97 | **0.95792** (ref `59097229`; the 0.20 step past it scored 0.95781) | Short by 0.01208 |
| Private leaderboard | 0.97 | Not published. On the current 0.953697 blend, the best of 80 private-sized draws is **0.95642** | Not observed, and outside the measured slice distribution |
| Leak-free 5-fold OOF | — | **0.953697** at 0.45 monya1 + 0.55 `loop_final` (the 0.20 mix was 0.953507) | Still about 0.0163 short of 0.97 |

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

The same draw, repeated for 80 trials on the current blend (0.45 monya1 + 0.55 `loop_final`, full-train AUC 0.953697), does not reach 0.97 either. The public-sized slice has mean 0.953602, standard deviation 0.002789, and maximum 0.960818 (0 of 80 at or above 0.97, 5.88 standard deviations from 0.97). The private-sized slice has mean 0.953836, standard deviation 0.001120, and maximum **0.95642** (0 of 80 at or above 0.97, 14.43 standard deviations from 0.97).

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

Pooled out-of-fold AUC is **0.953375** (+5.88 bps). The test file uses the median weight, 0.50. Submission ref `59096825` scored **0.95292** on the public leaderboard. That is the same leak-free band as the previous fortress (0.95294). The best public score is **0.95792**. A further step past that file scored 0.95781.

## Files selected on Kaggle

Until the private leaderboard is published, the two files already on the board are:

1. Public file: ref `59097229`, public ROC-AUC **0.95792**. This is the public notebook file. Stepping past it (ref `59097158`) scored 0.95781, and the zone fix alone (ref `59097065`) scored 0.95764.
2. Leak-free file: ref `59099659`, public ROC-AUC **0.95301**, OOF **0.953507**. This replaces ref `59096825` (public 0.95292, OOF 0.953375).

Neither is a 0.97 score.

## Later checks, same day

These files were scored against the fixed 0.50/0.50 rank blend of the v63 fortress and the 34-model stack (pooled AUC **0.953398**). None of them is a route to 0.97.

| Candidate | Out-of-fold AUC | Rank correlation with the blend | Result |
| :--- | ---: | ---: | :--- |
| Areeb N30 calibrated OOF | 0.951823 | 0.982 | Below the blend. The public file titled 0.95793 has rank correlation 0.999999 with ref `59097229`. |
| Samet 312-member L2 stack (author's number) | 0.95272 | — | Author reports public **0.95311**. Below the blend. |
| Masaya Kawamata GPT-2 target-first | 0.950027 | 0.963 | Fold-safe weight 0 on all five folds. A 5% weight costs 0.49 bps. |
| Weni BPE LightGBM (best of seven) | 0.950931 | 0.977 | Weight 0. The diverse RealMLP member is 0.943683 at correlation 0.848 and also loses. |
| `loop_final_oof.npy` | 0.953293 | 0.982 | A fixed 0.20 weight lifts every fold. |

The `loop_final` mix at weight 0.20 reached pooled AUC **0.953507** and public **0.95301** (ref `59099659`). A later grid on the same three ranks found a better fixed point: weight 0 on v63, **0.45** on the monya1 stack, and **0.55** on `loop_final`. Against the 0.20 mix the fold changes are +1.71, +2.30, +0.85, +1.29, and +2.86 bps. Pooled AUC is **0.953697**. Choosing the weight on the other folds still lifts every holdout (+1.09, +2.02, +0.51, +1.38, +2.79 bps). That file was submitted as ref `59105249` and scored **0.95282** public, 0.00019 below ref `59099659`. The public peak remains **0.95792**. The private column is still empty, and the file does not create the concordant pairs a 0.97 ranker needs.

The gap between this blend and the 0.95792 file is not a missing fraud feature. A ridge model fit only on the test rows, aimed at that file's ranks, scores **0.165** against the training labels. The opposite direction scores 0.835. Adding the label-aligned direction at a 2% weight drops every fold, by 1.5 to 3.0 bps.

A logit mix of the raw probabilities, 0.40 on monya and 0.60 on `loop_final`, reaches **0.953788** and lifts every fold (+2.16, +0.25, +0.27, +0.72, +1.02 bps). Adding the published zero-fraud zone reaches **0.953834**. Both gains are smaller than the +1.90 bps out-of-fold increase that came back as a public loss, so neither file was submitted.

The wider Z1–Z14 zone from the retitled 0.95798 guide covers 66,749 training rows. Under cutoffs chosen on the full training labels it contains no fraud in any fold, and pushing those rows under the logit mix reaches **0.953887**. That is +1.90 bps over the submitted rank blend, the same size of gain that already reversed on the public board, so it was not submitted. Refitting the extra hours cutoff inside each training fold puts one fraud into a holdout and drops that fold by 1.14 bps. The best unused local file, loop v44, scores 0.952981; a 2% weight drops three folds. The Golem 9-model library tops out at 0.947138. None of these is a 0.97 model.

Checks after that note stay below the same mix. The 38-feature stack scores 0.950637. Today's four-model GBDT pack tops out at a tuned LightGBM of 0.947775. A fold-fit booster on the two ranks plus the raw risk columns scores 0.953501 and drops four folds. The 70-member bank's manifest tops out at 0.951506. A target-first GPT-2 scores 0.950428 and drops every fold at a 2% weight. Hand-built ratios and fraud rates taken from the original 20,000-row seed, including the joint category rates, drop every fold by 5 to 9 bps. None was submitted.

A later public notebook puts 0.72 of its blend on a leaderboard anchor file and states an out-of-fold stack of 0.952332 before that step. Its saved submission is an 897-byte stub. On our two members, a probit blend never lifts all five folds (best pooled change +0.07 bps). Using the rank order in the body and the logit order only in the top tail is worse than the logit mix at every cutoff. The top 1% of the logit mix is already 68.2% fraud, and replacing that order with CVV retries drops the pooled score by 17.68 bps. The 110 frauds in the bottom half are not separable by a linear model fit only on that half. None of these was submitted.

A geometric mean of the two probabilities drops every fold. Fold-safe target rates of the exact velocity, merchant risk, and amount values drop the mix by 5.08, 4.59, and 8.15 bps. A 10 by 10 velocity-by-risk grid scores 0.8072 alone and drops 3.23 bps at a 2% weight. Category by foreign flag by auth scores 0.7684 and drops 5.14 bps. The RealMLP notebook finished at out-of-fold **0.950392**. A 2% weight drops three folds. On the test rows its rank correlation is 0.969 with the logit mix and 0.960 with the 0.95792 file. Shifting the low-ranked half 30% toward the monya rank lifts every fold, by 0.55 bps pooled, with the smallest fold at +0.03 bps. Adding the nested merchant-risk cutoff, 12,736 holdout rows and 0 frauds, on top of that shift reaches +0.87 bps versus the logit mix (fold deltas +0.62, +0.90, +1.23, +0.31, +1.37). Versus the submitted rank blend that is about +1.78 bps, still under the +1.90 bps gain that reversed on the public board, so it was not submitted. The label-mined Z1–Z14 zone on the same shift reaches +1.56 bps versus the logit mix, but those cutoffs were chosen on the full training labels. The nested +0.87 bps figure is the one that counts, and it was not submitted. None of these is a 0.97 model.

A local scan of 94 out-of-fold arrays found six leak-free files at or above 0.9530. The other five are the v45–v48 stacks at 0.953099–0.953100, all below this blend. Leaked empirical-Bayes arrays were left out.

## What was checked against the 0.953507 blend

The same-day checks below use the 0.20 `loop_final` mix (pooled AUC **0.953507**). None of them was submitted.

| Check | Own AUC | Result |
| :--- | ---: | :--- |
| Sovereign vault fortress, best of six pillars | 0.952562 | Weight 0. The title's 0.95423 is an older public-file label. |
| Sanika tuned LightGBM, updated 2026-11-29 | 0.947775 | Below the blend. |
| Next2060 count-pair GLM boost, best of five | 0.951016 | Weight 0. |
| First decimal digit, best column `merchant_risk_score` | 0.5934 | Weight 0. |
| Exact-value fraud rate, `merchant_risk_score` | 0.7487 | Weight 0. The value is already in the trees. |
| Low-cardinality target encoding, best column `cvv_retry_count` | 0.7056 | Weight 0 for all 15 columns. |
| Distance contrast to the original 20,000-row seed | 0.631 | Rank correlation 0.339. A 2% weight costs 6.6 bps. Gating it to the middle of the ranking still loses on four of five folds. |
| Best risk × amount × velocity cell, chosen on the other folds | — | Holdout changes −0.07, −0.26, −0.59, and −1.17 bps. Pooled **0.953465**. |

Of 11,689 frauds, 11,578 are already ranked above the median. The remaining 111 have a mean merchant risk of 34.1, against 35.0 for non-frauds, and the warning flags are off. There is no slice in the raw table that lifts those rows without lifting a larger set of legitimate ones.

Published cross-validation numbers from other teams sit in the same band: a 312-model stack at 0.95272, a GLM-and-digit-key stack at 0.95254, and a third GPT-2 that moves one nested CV from 0.95206 to 0.95213. Jason Seol's public 0.97051 has no notebook. A 50-probe simulation on a public-sized slice gains 0.00027 there and loses 0.00010 on the private-sized slice.

A single fold-safe lookup on the joint key of risk (20 bins), velocity (10), amount (10), CVV retries, new-merchant, foreign, and authentication method has 34,309 cells and scores **0.819738** by itself. A 2% weight on that lookup lowers the 0.953507 blend by 2.10 bps. At 5%, every fold falls, by 8.9 to 12.2 bps. The cents digit and the integer part of the same columns, and three GPU members whose best out-of-fold AUC is 0.946592, also get weight 0. The private column on ref `59097229` is still empty.
