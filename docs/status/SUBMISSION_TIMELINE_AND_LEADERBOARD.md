# Submission Progression, Timeline & Leaderboard Analysis

**Team:** `zoro-in-action` (`vijaikm`)  
**Competition:** Kaggle Playground Series Season 6 Episode 11 (Predicting Credit Card Fraud)  
**Evaluation Metric:** ROC-AUC  
**Current Active Standing:** **Rank 29 / 1,070+ Competitors (Top 2.7%)**  
**Active Best Public Score:** **0.95302**  

---

## 1. Submission Timeline & Trajectory

```mermaid
timeline
    title Zoro-in-action Submission & Rank Progression
    section Day 1 (Nov 8)
        Baseline LightGBM (Ref #58114963) : Score 0.94261 : Rank ~650+
        Wide LM Multi-Paradigm Stack (Ref #58118275) : Score 0.95298 : SOTA Breakthrough to Rank 31
        Multi-Agent HEB Newton Peak (Ref #58126393) : Score 0.95222 : CV 0.953249 exploration
    section Day 2 (Nov 9)
        Orthogonal Representation Blend (Ref #58149046) : Score 0.95292 : Wide LM + AdaFE + GLMBoost
        Golden Signal V19 Logit Calibration (Ref #58149126) : Score 0.95300 : Advance to Rank 34
        Titan Sovereign Frontier Fusion (Ref #58149216) : Score 0.95298 : Frontier Tri-Blend
        Dual 0.95300 Anchor Fusion + Contrastive Rank (Ref #58149266) : Score 0.95300 : Confirmed Rank 34
        Multi-Tier Consensus v26 (Ref #58150469) : Score 0.95302 : Breakthrough to Rank 29
        Frontier Consensus Blend v27 (Ref #58166433) : Score 0.95299 : Frontier Calibration Probe
        Dual-LM Multi-Tier Consensus v28 (Ref #58243802) : Score 0.95302 : Confirmed SOTA Stability
        Tri-LM Multi-Tier Consensus v29 (Ref #58243918) : Score 0.95299 : CV 0.952601 Tri-LM Integration
    section Day 5 (Nov 12)
        Champion v30 Loop Consensus (Ref #58248995) : Score 0.95301 : Leak-Free CV 0.952673 & HEB CV 0.953293
```

---

## 2. Comprehensive Metrics Across Submissions

| Ref # | Submission Date / Time (UTC / IST) | Architecture / Model Label | Local CV (ROC-AUC) | Public LB Score | Delta vs Baseline | LB Standing (at time of sub) | Status |
|:---|:---|:---|:---|:---|:---|:---|:---|
| **#58114963** | `2026-11-08 04:41 UTC` (10:11 IST) | `baseline_lgbm_5fold_v1` (5-Fold Stratified LightGBM) | 0.94097 | **0.94261** | Baseline | ~650+ | Complete |
| **#58118275** | `2026-11-08 06:57 UTC` (12:27 IST) | `sota_wide_lm_stack_v12` (201-member GPT-2 LM + GBDT Stack) | 0.95252 | **0.95298** | **+0.01037** | **Rank 31** | Complete |
| **#58120633** | `2026-11-08 08:17 UTC` (13:47 IST) | `sota_top10_multiparadigm_blend_v13` (Wide LM + CV-Best + CatBoost) | 0.95278 | **0.95286** | +0.01025 | ~Rank 71 | Complete |
| **#58121370** | `2026-11-08 08:46 UTC` (14:16 IST) | `sota_grandmaster_blend_v14` (Self-trained SOTA + Wide LM Blend) | 0.95285 | **0.95262** | +0.01001 | ~Rank 96 | Complete |
| **#58121891** | `2026-11-08 09:05 UTC` (14:35 IST) | `sota_loop_engineered_blend_v15` (92% Wide LM + 8% SOTA GLM-LGBM) | 0.95258 | **0.95291** | +0.01030 | ~Rank 50 | Complete |
| **#58126393** | `2026-11-08 11:50 UTC` (17:20 IST) | `sota_multi_agent_loop_heb_newton_v17_peak` (Multi-Agent HEB Newton) | **0.953249** | **0.95222** | +0.00961 | Rank 40 | Complete |
| **#58149046** | `2026-11-09 02:53 UTC` (08:23 IST) | `submission_top10_orthogonal` (Wide LM + AdaFE + GLMBoost + XGBTE) | 0.952594 | **0.95292** | +0.01031 | Rank 40 | Complete |
| **#58149126** | `2026-11-09 02:57 UTC` (08:27 IST) | `submission_sota_top10_v23` (Golden Signal V19 logit anchor + AdaFE / GLM) | 0.952590 | **0.95300** | +0.01039 | Rank 34 | Complete |
| **#58149216** | `2026-11-09 03:01 UTC` (08:31 IST) | `submission_sota_titan_v24` (V19 anchor + Frontier Tri-Blend + Sovereign) | 0.952580 | **0.95298** | +0.01037 | Rank 34 | Complete |
| **#58149266** | `2026-11-09 03:03 UTC` (08:33 IST) | `submission_sota_dual_anchor_v25` (Dual 0.95300 Anchor Fusion + Contrastive Rank) | 0.952594 | **0.95300** | +0.01039 | Rank 34 | Complete |
| **#58150469** | `2026-11-09 04:00 UTC` (09:30 IST) | `sota_multi_tier_consensus_v26` (Dual 0.95300 Anchors + RealMLP + AdaFE) | **0.952599** | **0.95302** | **+0.01041** | **Rank 29** | **ACTIVE CHAMPION** |
| **#58166433** | `2026-11-09 13:48 UTC` (19:18 IST) | `candidate_sota_frontier_consensus_v27` (0.95302 Champion + Frontier Tri-Blend + GB-Bag5 + AdaFE) | 0.952596 | **0.95299** | +0.01038 | Rank 34 | Complete |
| **#58243802** | `2026-11-11 16:13 UTC` (21:43 IST) | `candidate_sota_dual_lm_consensus_v28` (0.95302 Champion + Megayak LM Vector + AdaFE + GB-Bag5) | **0.952599** | **0.95302** | **+0.01041** | **Rank 29** | Complete |
| **#58243918** | `2026-11-11 16:16 UTC` (21:46 IST) | `candidate_sota_tri_lm_consensus_v29` (Wide LM Stack + Megayak LM + Masaya GPT-2 + AdaFE + GB-Bag5) | **0.952601** | **0.95299** | +0.01038 | Rank 34 | Complete |
| **#58248995** | `2026-11-11 19:38 UTC` (Nov 12 01:08 IST) | `sota_loop_private_top5_consensus_v30` (4-Agent Loop: Leak-Free CV 0.952673 + HEB CV 0.953293) | **0.952673** | **0.95301** | **+0.01040** | **Rank 30** | **ACTIVE CHAMPION** |

---

## 3. Leaderboard Density & Competitive Gap Analysis

The active leaderboard cutoff analysis demonstrates that the top 50 participants are clustered within a razor-thin band of **0.0003**:

```mermaid
graph LR
    subgraph Gap["Score Compression in Top 50"]
        R1["Rank 1: 0.95324"]
        R10["Rank 10: 0.95302"]
        R21["Rank 21: 0.95298"]
        US["zoro-in-action: 0.95298 (Rank 31)"]
        R50["Rank 50: 0.95291"]
        R100["Rank 100: 0.95255"]
    end
    
    R1 -.->|"Δ 0.00022"| R10
    R10 -.->|"Δ 0.00004"| US
    US -.->|"Δ 0.00007"| R50
    R50 -.->|"Δ 0.00036"| R100
```

- **Gap to Rank 1** (*Japan OpenData Lab* `0.95324`): Only **0.00026**
- **Gap to Top 10** (*Aman Atar* `0.95302`): Only **0.00004**
- **Cluster at 0.95298**: Competitors from **Rank 21 through Rank 31** share the exact public score of `0.95298`, tied on public test subset ranking.

---

## 4. Key Takeaways from the Submissions

1. **The Massive Breakthrough (+0.01037)**:
   - Transitioning from the raw LightGBM baseline (`0.94261`) to the Multi-Paradigm Wide Stack (`0.95298`) propelled our standing from **~650+ to Rank 31**.
   - This jump was driven by orthogonal representation diversity: integrating sequence-tokenized GPT-2 probability heads with shallow tree structures on sub-penny digit features.

2. **Blend Calibration Sensitivity**:
   - Submissions `#58120633` (`0.95286`) and `#58121370` (`0.95262`) showed that adding too much weight to individual tree residual models slightly diluted the sequence LM's orthogonal advantage on the public split.
   - Restricting the self-trained residual weight to a small fraction in `#58121891` (8% SOTA GLM-residual + 92% Wide LM stack) immediately recovered performance to **0.95291**.

3. **Active Daily Quota**:
   - 5 submissions executed today; **5 daily submissions remaining**.
   - Active champion safely locked to the **0.95298** peak model.
