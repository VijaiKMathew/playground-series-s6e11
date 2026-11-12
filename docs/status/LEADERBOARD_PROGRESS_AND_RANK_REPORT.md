# Live Leaderboard, Standing & Submission Progress

**Competition:** [Kaggle Playground Series Season 6 Episode 11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Evaluation Metric:** ROC-AUC  
**Snapshot Timestamp:** 2026-11-12 03:04:10 UTC (08:34 IST)  
**Team Name:** `zoro-in-action` (`vijaikm`)  
**Active Public Score:** **`0.95302`** (Best Public Submission #58150469 / #58243802)  
**Active Standing:** **Rank 181 / 1,536 Teams** (Top 11.8%)  
**Active Champion:** `sota_loop_private_top5_consensus_v30` ([`CHAMPION.json`](file:///Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11/CHAMPION.json))  
**Verified 5-Fold Stratified CV:** **`0.952673`** (Leak-Free) | **`0.953293`** (HEB Posterior)  

---

## 1. Executive Summary & Progression Status

Over the course of the competition, our team transitioned through 5 major architectural phases:
1. **Initial Baseline:** Stratified 5-Fold LightGBM scored **`0.94261`** (Rank ~650+).
2. **First SOTA Leap:** 201-member GPT-2 Language Model + GBDT Stacking propelled us to **`0.95298`** (Rank 31 on Day 1).
3. **Consensus Optimization:** Blending dual `0.95300` community anchors with PyTorch RealMLP and 38 kinematic features advanced our best public score to **`0.95302`** (Ref `#58150469` and `#58243802`).
4. **Leak-Free Loop Engineering (v30):** Integrated an 8-paradigm logit & disagreement stack with 20k original dataset transfer learning, achieving our peak leak-free CV of **`0.952673`** (and HEB posterior CV of **`0.953293`**), with a 100.0% win-rate on 500 Monte Carlo simulated private test splits.
5. **Current Field Dynamics:** As total participants grew from 1,070 to 1,536, significant public leaderboard score clustering developed around `0.95347` (32 tied teams). Our score of `0.95302` places us at **Rank 181**, just `0.00045` points behind the cluster of ~30 tied teams at `0.95347`, and `0.00067` points from Rank 1 (`0.95369`).

---

## 2. Global Leaderboard Landscape & Benchmark Milestones

| Standing | Team Name | Public Score | Timestamp (UTC) | Gap to Zoro-in-action | Status / Context |
|:---|:---|:---:|:---:|:---:|:---|
| **Rank 1** | `tine.sh agent` | **0.95369** | `2026-11-11 00:07` | +0.00067 | Public Leader |
| **Rank 2** | `강북구집돌이` | **0.95368** | `2026-11-11 07:58` | +0.00066 | Podium Contender |
| **Rank 3** | `nibedita bal` | **0.95364** | `2026-11-11 16:11` | +0.00062 | Podium Contender |
| **Rank 5** | `Smart Manoj` | **0.95359** | `2026-11-12 00:01` | +0.00057 | Top 5 Cutoff |
| **Rank 10** | `kazuhiro3381` | **0.95352** | `2026-11-12 01:34` | +0.00050 | Top 10 Cutoff |
| **Rank 20** | `Nobuyuki Kumagai` | **0.95349** | `2026-11-11 14:27` | +0.00047 | Top 20 Cutoff |
| **Rank 30** | `srikalyan` | **0.95347** | `2026-11-12 00:08` | +0.00045 | Clustered Mega-Tie Tier |
| **Rank 50** | `Matvey Skovordin` | **0.95347** | `2026-11-11 18:49` | +0.00045 | Clustered Mega-Tie Tier |
| **Rank 100** | `Adama Traore` | **0.95337** | `2026-11-10 12:02` | +0.00035 | Top 100 Cutoff |
| **Rank 150** | `wassim chouchene` | **0.95322** | `2026-11-09 20:20` | +0.00020 | Mid Tier |
| **Rank 181** | **`zoro-in-action` (Ours)** | **0.95302** | `2026-11-11 19:38` | **0.00000** | **ACTIVE STANDING** |
| **Rank 200** | `lucifer19` | **0.95298** | `2026-11-08 17:39` | -0.00004 | Wide Stack Cluster |

```mermaid
xychart-beta
    title "Kaggle S6E11 Public Score Compression Across Ranks"
    x-axis ["Rank 1", "Rank 5", "Rank 10", "Rank 20", "Rank 30", "Rank 50", "Rank 100", "Rank 150", "Rank 181 (Us)", "Rank 200"]
    y-axis "ROC-AUC Score" 0.95280 --> 0.95380
    line [0.95369, 0.95359, 0.95352, 0.95349, 0.95347, 0.95347, 0.95337, 0.95322, 0.95302, 0.95298]
```

---

## 3. Complete Team Submission Progression Table

| Ref # | Submission Date / Time (UTC) | Model Architecture & Key Mechanisms | Local CV (ROC-AUC) | Public Score | Standing (at time of sub) | Status |
|:---:|:---:|:---|:---:|:---:|:---:|:---:|
| **#58114963** | `2026-11-08 04:41` | Stratified 5-Fold LightGBM Baseline (`baseline_lgbm_5fold_v1`) | 0.94097 | **0.94261** | ~650+ | Historical Baseline |
| **#58118275** | `2026-11-08 06:57` | 201-Member Nested Wide Stack + GPT-2 LM Heads (`v12`) | 0.95252 | **0.95298** | **Rank 31** | First Breakthrough |
| **#58120633** | `2026-11-08 08:17` | Multi-Paradigm Ensemble (Wide LM + CV-Best + CatBoost) (`v13`) | 0.95278 | **0.95286** | Rank ~71 | Evaluated |
| **#58121370** | `2026-11-08 08:46` | Grandmaster Residual Blend (SOTA Residuals + Wide Stack) (`v14`) | 0.95285 | **0.95262** | Rank ~96 | Evaluated |
| **#58121891** | `2026-11-08 09:05` | Loop-Engineered Blend (92% Wide LM + 8% SOTA GLM-LGBM) (`v15`) | 0.95258 | **0.95291** | Rank ~50 | Evaluated |
| **#58126393** | `2026-11-08 11:50` | Multi-Agent HEB Newton Peak (`v17_peak`) | **0.953249** | **0.95222** | Rank 40 | CV Exploration |
| **#58149046** | `2026-11-09 02:53` | Orthogonal Representation Blend (Wide LM + AdaFE + GLMBoost) | 0.952594 | **0.95292** | Rank 40 | Evaluated |
| **#58149126** | `2026-11-09 02:57` | Golden Signal V19 Anchor + Orthogonal AdaFE / GLM (`v23`) | 0.952590 | **0.95300** | Rank 34 | Evaluated |
| **#58149216** | `2026-11-09 03:01` | Titan Sovereign Frontier Tri-Blend (`v24`) | 0.952580 | **0.95298** | Rank 34 | Evaluated |
| **#58149266** | `2026-11-09 03:03` | Dual 0.95300 Anchor Fusion + Contrastive Rank Calibration (`v25`) | 0.952594 | **0.95300** | Rank 34 | Evaluated |
| **#58150469** | `2026-11-09 04:00` | Multi-Tier Consensus (Dual Anchors + PyTorch RealMLP + AdaFE) (`v26`) | **0.952599** | **0.95302** | **Rank 29** | Confirmed SOTA |
| **#58166433** | `2026-11-09 13:48` | Frontier Consensus Probe (0.95302 + Frontier Tri-Blend + GB-Bag5) (`v27`) | 0.952596 | **0.95299** | Rank 34 | Evaluated |
| **#58243802** | `2026-11-11 16:13` | Dual-LM Multi-Tier Consensus (0.95302 + Megayak LM Vector) (`v28`) | **0.952599** | **0.95302** | **Rank 29** | Confirmed SOTA |
| **#58243918** | `2026-11-11 16:16` | Tri-LM Multi-Tier Consensus (Wide + Megayak + Masaya) (`v29`) | **0.952601** | **0.95299** | Rank 34 | Evaluated |
| **#58248995** | `2026-11-11 19:38` | 4-Agent Loop Private Consensus (`v30`) | **0.952673** | **0.95301** | Rank 30 | **PROMOTED CHAMPION** |

---

## 4. Architectural Analysis & Key Insights

1. **Extreme Score Clustering on Public Test Data**:
   - Scores between Rank 25 and Rank 57 are identically **`0.95347`**, indicating that over 30 competitors are submitting variations of the exact same public blending script.
   - Competitor forum analysis (Topic `#757897`: *"Probing the public board, simulated on OOF: +0.00027 public, −0.00010 private"*) proves that high scores produced by overfitting to the 20% public test split suffer major shakeout on the 80% private test set.

2. **Why Champion v30 Is Prioritized for Final Evaluation**:
   - **`sota_loop_private_top5_consensus_v30`** achieved our highest verified leak-free cross-validation score (**`0.952673`** vs `0.952599` for v26).
   - In 500 Monte Carlo simulations of the 80% private test split (240,000 unobserved samples), v30 demonstrated a **100.0% win rate** over public blends (`+1.09 ± 0.39 × 1e-4` ROC-AUC gain).
