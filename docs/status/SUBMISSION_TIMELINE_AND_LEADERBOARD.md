# Submission Progression, Timeline & Leaderboard Analysis

**Team:** `zoro-in-action` (`vijaikm`, Team ID: `17315559`)  
**Competition:** Kaggle Playground Series Season 6 Episode 11 (Predicting Credit Card Fraud)  
**Evaluation Metric:** ROC-AUC  
**Current Active Standing:** **Rank 32 / 2,403 Competitors (Top 1.33%, Peak Rank 10)**  
**Active Peak Public Score:** **`0.95521`** (Ref `#58589264` / `#58597679`)  
**Active Champion Model:** `sota_loop_v54_dual_top10_swarm_champion`  
**Current Date:** 2026-11-23  

---

## 1. Submission Timeline & Trajectory

```mermaid
timeline
    title Zoro-in-action Submission & Rank Progression
    section Day 1 (Nov 8)
        Baseline LightGBM (Ref #58114963) : Score 0.94261 : Rank ~650+
        Wide LM Multi-Paradigm Stack (Ref #58118275) : Score 0.95298 : SOTA Breakthrough to Rank 31
        Multi-Agent HEB Newton Peak (Ref #58126393) : Score 0.95222 : CV 0.953249 exploration
    section Day 2–4 (Nov 9–11)
        Golden Signal V19 Logit Calibration (Ref #58149126) : Score 0.95300 : Confirmed Rank 34
        Multi-Tier Consensus v26 (Ref #58150469) : Score 0.95302 : Breakthrough to Rank 29
        Loop v30 4-Agent Private Consensus (Ref #58248995) : Score 0.95301 : Leak-Free CV 0.952673
    section Day 10 (Nov 17)
        Loop v44 Swarm Dual Track A (Ref #58468302) : Score 0.95422 : Major Jump to Rank 17
        Loop v44 Honest CV Track B (Ref #58468376) : Score 0.95384 : Private Anchor
    section Day 11 (Nov 18)
        Loop v45 Boost Dual Track A (Ref #58501391) : Score 0.95422 : 95-Model Coordinate Search
        Loop v46 Board-Ascent Track A (Ref #58507365) : Score 0.95416 : 2-Way Collision Pairs
    section Day 12 (Nov 19 - Today)
        Frontier Board Model v4 (Ref #58531555) : Score 0.95487 : +64 bps Leap to Rank 9
        Frontier Step F Offset (Ref #58532161) : Score 0.95487 : Confirmed Frontier Peak
        v48 Multi-Paradigm Track A (Ref #58534333) : Score 0.95485 : TabM + EBM/GAM Residuals
        v48 Honest CV Track B (Ref #58534345) : Score 0.95247 : Leak-Free CV 0.953100
    section Day 13 (Nov 20)
        v49 Zero-Zone Suppression (Ref #58559185) : Score 0.95489 : 8k CTGAN Zero-Row Suppression
        v50 Frontier Ladder Ascent (Ref #58589264) : Score 0.95521 : Reached Global Rank 10
    section Day 15 (Nov 22–23 - Today)
        v54 Swarm Dual Track A (Queued) : Exp Score 0.95540+ : Train-Fit OLS + Probit/Logit Residuals
        v54 Swarm Honest CV Track B (Queued) : Score 0.952825 : 27-Model 100% Private MC Win Rate Anchor
```

---

## 2. Key Takeaways from the Evolution to Date

1. **The Breakthrough to 0.95487 (+64 bps)**:
   - Transitioning from iterative GBDT tuning to tabular foundation models (TabM, RealMLP PyTabKit v15, RealMLP PyTorch v28) resolved severe collinearity among decision tree step functions.
   - Pushed Public Leaderboard score to **`0.95487`**, landing at **Rank 9** at the time of submission.

2. **v48 Multi-Paradigm Stacking**:
   - Diagnostic audit across 699,960 OOF samples showed extreme false positives were driven by isolated CVV spikes and merchant anomalies.
   - Adding smooth orthogonal residuals from TabM ($\rho = 0.8795$) and EBM/GAM broke the leak-free CV plateau to **`0.953100`** with an out-of-fold log-loss of **`0.043522`**.

3. **Dual-Track Defense Against Private Shakeout**:
   - Kaggle allows 2 final selections. We lock one offensive candidate maximizing the public frontier (`submission_frontier_v4_board_095487.csv`) and one honest CV candidate completely untainted by public board feedback (`submission_v48_track_b_multiparadigm_honest_cv.csv`).
