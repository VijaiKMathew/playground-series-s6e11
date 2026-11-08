# Harness Engineering & Multi-Agent Loop Impact Tracker

**Competition:** Playground Series Season 6 Episode 11 (`playground-series-s6e11` — Predicting Credit Card Fraud)  
**Target Metric:** 5-Fold Stratified ROC AUC (Higher is better)  
**Tracking Mode:** Multi-Agent Evolutionary Keep-Prune Loop Engineering  
**Last Updated:** 2026-11-08 (via `src/loop_engine.py`)  

## 1. Executive Summary & Impact Overview

* **Baseline 201-Member Wide LM Stack CV:** `0.952565` (`wide_lm_stack_nested.npy`)
* **Self-Trained SOTA Blend (v15) CV:** `0.952575` (`0.92 * wide_lm_stack + 0.08 * sota_glm_boost`)
* **Current Multi-Agent Loop Champion CV (v16):** **`0.953231`** (`sota_multi_agent_loop_heb_newton_v16`)
* **Total Metric Gain Over Wide LM Stack Baseline:** **`+0.000666`** ROC AUC (`[0.952387, 0.953277, 0.957739, 0.953400, 0.949357]`)

## 2. Cumulative Performance Progression by Multi-Agent Loop Stage

| Milestone / Architecture Stage | Verified CV (ROC AUC) | $\Delta$ Gain | Governing Agent / Layer | Specific Mechanism |
| :--- | :---: | :---: | :--- | :--- |
| **0. Wide LM Stack Baseline** | `0.952565` | `0.000000` | Baseline Artifact | 201-member nested stack with GPT-2 target-first language models (`wide_lm_stack_nested`). |
| **1. Self-Trained SOTA GLM-Boost Blend** | `0.952575` | `+0.000010` | Agent 2 (Multi-Paradigm Stacker) | `0.92 * wide_lm_stack_nested + 0.08 * oof_sota_model` (61-key OOF TE + Newton-Cholesky GLM + 4-leaf LightGBM). |
| **2. Contrastive Signed Rank De-Biasing** | `0.952602` | `+0.000027` | Agent 2 (Multi-Paradigm Stacker) | Signed rank adjustments (`-0.045 * glm_ohk2_bag`, `-0.035 * masaya_gpt2`, `-0.020 * glm_ohk_c01`, `+0.025 * gb_s4`). |
| **3. 2-Way Digit & Risk HEB Newton Loop** | `0.952697` | `+0.000095` | Agent 1 (Digit & Value Residual Loop) | 10 accepted Hierarchical Empirical-Bayes (HEB) Newton residual tables on 2-way cent & risk keys (`Iter 06–15`). |
| **4. Multi-Way HEB Newton Interaction Loop** | **`0.953231`** | **`+0.000534`** | Agent 3 (Multi-Way HEB Booster) | 42 accepted 2-way and 3-way cent $\times$ demographic $\times$ channel/device/auth Newton residual tables (`Iter 16–57`), with automatic Keep-Prune rejection of regressive tables. |
