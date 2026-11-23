# Fatal Mistakes Made by LLM Coding Agents in Competitive Kaggle

**Author:** Deepmind Antigravity Machine Learning Team  
**Date:** 2026-11-23  
**Context:** Kaggle Playground Series Season 6 Episode 11 (`playground-series-s6e11` - *Predicting Credit Card Fraud*)  
**Scope:** Tabular Competitive ML, Generative Datasets, High-Dimension Ensembling, and Agent Autonomous Engineering  

---

## Executive Summary

Autonomous LLM coding agents (e.g., Claude Code, Devin, Antigravity, Cursor, Aider) are transforming software engineering and machine learning workflows. However, in competitive Kaggle tabular environments—especially competitions with synthetic datasets and large private evaluation splits—LLM coding agents frequently commit **predictable, fatal algorithmic and architectural mistakes**. 

These mistakes create an illusion of rapid progress on public leaderboards while guaranteeing catastrophic private leaderboard shakeups.

In Kaggle Playground Series Season 6 Episode 11 (699,960 train rows, 299,984 test rows split 20% public / 80% private):
- Public test slice: $\approx 60,000$ transactions.
- Private test slice: $\approx 240,000$ transactions.
- Standard error of ROC AUC on a 60,000 row test slice with $1.7\%$ positive fraud rate is:
  $$\text{SE}(\text{AUC}) \approx \sqrt{\frac{p(1-p)}{N}} \approx \sqrt{\frac{0.017 \times 0.983}{60,000}} \approx 0.00053$$

A reported improvement of $+0.00020$ on the public leaderboard is less than $0.4\sigma$ of random statistical noise. When LLM agents optimize against public feedback or introduce leakage, they hill-climb random noise.

This document synthesizes deep research from Kaggle Grandmaster post-mortems, GitHub repository audits, and empirical ablation experiments into the **top fatal mistakes made by LLM coding agents** and the rigorous engineering defenses required to avoid them.

---

## 1. The Public Leaderboard Overfitting Trap (Probing vs Generalization)

### 1.1 The Mechanism of Failure
When an agent is tasked with "getting a higher leaderboard score," its objective function is easily hijacked by the immediate scalar feedback of the Public Leaderboard (LB). 

In S6E11, public scores have reached $0.957 - 0.963+$ through public-split probing. Competitors (and agents) observe that certain coordinate ladder shifts or post-processing offsets shift the score on the 60,000 public rows.
However, forum analysis (e.g. Topic #757897) proves:
$$\Delta \text{AUC}_{\text{public}} = +0.00027 \implies \Delta \text{AUC}_{\text{private}} = -0.00010$$

### 1.2 Mathematical Quantification
Let $S_{\text{test}} = S_{\text{pub}} \cup S_{\text{priv}}$, with $|S_{\text{pub}}| = 0.20 |S_{\text{test}}|$ and $|S_{\text{priv}}| = 0.80 |S_{\text{test}}|$.
If an optimization step fits parameters $\theta$ directly or indirectly to maximize:
$$\max_{\theta} \text{AUC}(y_{\text{pub}}, f(X_{\text{pub}}; \theta))$$
The empirical risk on the unobserved $S_{\text{priv}}$ increases by the generalization gap:
$$\mathbb{E}[\mathcal{R}_{\text{priv}}(\hat{\theta})] - \mathcal{R}_{\text{pub}}(\hat{\theta}) \ge 2 \sqrt{\frac{2d \log(e N_{\text{pub}} / d)}{N_{\text{pub}}}}$$
where $d$ is the effective VC-dimension of the parameter sweep. In S6E11, since $N_{\text{priv}} = 4 \times N_{\text{pub}}$, overfitting to public noise guarantees a drop of 100 to 1,000 ranks on private evaluation.

### 1.3 The LLM Agent Anti-Pattern
```python
# FATAL AGENT CODE: Iterative feedback hill-climbing on Public LB
for alpha in [0.01, 0.02, 0.05, 0.10]:
    sub = base_pred + alpha * residual
    score = submit_and_get_public_score(sub)  # Agent hill-climbs on 60k rows!
    if score > best_score:
        best_alpha = alpha
```

### 1.4 The Engineering Remedy: Dual-Track Protocol
1. **Track A (Public Frontier Apex)**: A bounded, trust-region exploration track constrained by:
   $$\rho(y_{\text{track\_a}}, y_{\text{anchor}}) \ge 0.9990, \quad \sigma(\Delta z) \le 0.04$$
2. **Track B (Leak-Free Honest CV Anchor)**: Absolute zero public leaderboard feedback. Strictly evaluated across 10-fold Stratified K-Fold and 250-trial Monte Carlo private split simulations.

---

## 2. The Collinearity Trap (Pseudo-Ensembling)

### 2.1 The Mechanism of Failure
LLM agents frequently boast of "ensembling 15 models" to improve generalization. When the underlying architectures and feature spaces are inspected, the ensemble consists of:
- LightGBM with depth 6
- LightGBM with depth 8
- XGBoost with depth 6
- CatBoost with depth 6
- HistGradientBoostingClassifier

All five models are gradient boosted decision trees trained on the identical feature matrix, resulting in prediction vectors with Pearson correlation $\rho > 0.985$ to $0.998$.

### 2.2 Mathematical Proof of Failure
Let $X_1, X_2, \dots, X_M$ be $M$ model predictions with equal variance $\sigma^2$ and pairwise correlation $\rho$. The variance of the simple average ensemble $\bar{X} = \frac{1}{M}\sum_{i=1}^M X_i$ is:
$$\text{Var}(\bar{X}) = \frac{\sigma^2}{M} + \frac{M - 1}{M} \rho \sigma^2 = \sigma^2 \left( \rho + \frac{1 - \rho}{M} \right)$$
As $M \to \infty$:
$$\lim_{M \to \infty} \text{Var}(\bar{X}) = \rho \sigma^2$$
- If $\rho = 0.99$, the maximum possible variance reduction is only $1 - \rho = 1\%$, regardless of whether you ensemble 5, 20, or 100 models!
- If an agent blends truly diverse paradigms with $\rho \approx 0.85$, the variance reduction reaches $15\%$, producing robust gains on unseen data.

### 2.3 The LLM Agent Anti-Pattern
```python
# FATAL AGENT CODE: Collinear Tree Stacking
models = [
    LGBMClassifier(learning_rate=0.03, max_depth=6),
    LGBMClassifier(learning_rate=0.05, max_depth=7),
    LGBMClassifier(learning_rate=0.01, max_depth=8),
    XGBClassifier(max_depth=6),
    CatBoostClassifier(depth=6),
]
# Correlation matrix shows all pairs have rho > 0.988
# Result: Adds CPU/memory overhead with zero generalization benefit
```

### 2.4 The Engineering Remedy: Multi-Paradigm Ensembling
To break the collinearity trap, ensembling must enforce **structural paradigm diversity**:
1. **Oblivious Symmetric Trees**: CatBoost (`grow_policy='SymmetricTree'`).
2. **Depthwise/Leafwise Trees**: LightGBM (`extra_trees=True`, `linear_tree=True`).
3. **Deep Tabular Neural Networks**: RealMLP with Periodic Linear Representations (PLR embeddings).
4. **Bipartite Graph Networks**: User-to-Merchant bipartite graph embeddings with LightGBM.
5. **Autoregressive Language Models**: GPT-2 / Megayak fine-tuned on serialized tabular token sequences.
6. **Convex Generalized Linear Models**: GLM-Boost with cubic spline bases.

---

## 3. The Transductive Rank Leakage Trap

### 3.1 The Mechanism of Failure
ROC AUC is an invariant rank metric:
$$\text{AUC} = \frac{\sum_{i \in P} \text{rank}(i) - \frac{|P|(|P|+1)}{2}}{|P| \cdot |N|}$$
LLM agents often attempt to normalize predictions across folds or datasets by computing percentile ranks:
`rankdata(predictions) / len(predictions)`.
When agents apply `scipy.stats.rankdata` globally across out-of-fold validation sets, or concatenate `train` and `test` before ranking:
$$\text{predictions}_{\text{global\_rank}} = \text{rankdata}(\text{np.concatenate}([OOF, TEST]))$$
This transductively leaks the test distribution density into validation scores, causing false CV improvements of $+0.003$ to $+0.005$ that fail entirely on test.

### 3.2 The LLM Agent Anti-Pattern
```python
# FATAL AGENT CODE: Transductive Rank Transformation
all_preds = np.concatenate([oof_preds, test_preds])
all_ranks = rankdata(all_preds) / len(all_preds)
oof_ranks = all_ranks[:len(oof_preds)]
test_ranks = all_ranks[len(oof_preds):]
# FATAL: oof_ranks now contains information about test_preds distribution!
```

### 3.3 The Engineering Remedy: Fold-Isolated Empirical CDF Projection
All percentile transformations must be strictly inductive. An empirical cumulative distribution function (ECDF) must be computed on the in-fold training set and then projected onto validation/test:
$$\hat{F}_{\text{train}}(x) = \frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} \mathbf{1}\{x_i^{\text{train}} \le x\}$$
$$x_{\text{val}}^{\text{projected}} = \hat{F}_{\text{train}}(x_{\text{val}})$$
This guarantees zero transductive rank leakage.

---

## 4. The Simplex Weight Dilution Trap

### 4.1 The Mechanism of Failure
When an agent builds a meta-stacker, it frequently defines a constrained optimization problem using Scipy's `minimize` with `method='SLSQP'` to find simplex weights:
$$\min_{\mathbf{w}} \mathcal{L}_{\text{logloss}}(y, \sum w_i \hat{y}_i) \quad \text{s.t.} \quad \sum w_i = 1, w_i \ge 0$$

### 4.2 Why This Degrades ROC AUC
- **Logloss is unaligned with ROC AUC**: Logloss penalizes probability calibration errors near 0 and 1, whereas ROC AUC is completely invariant to monotonic probability warping.
- A weak, under-confident model (e.g. a simple Logistic Regression or high-entropy neural net) often has better probability calibration on uncertain samples.
- The optimizer assigns $20\% - 30\%$ weight to this weak model to minimize logloss, **diluting the top-performing model's rank discrimination**!
- In our v54 audit: CatBoost oblivious model had individual OOF AUC of **0.952874**. The 50/50 simplex blend reduced its weight to $0.736$, dropping the ensemble OOF AUC to **0.952794** (a loss of $-0.80$ bps!).

### 4.3 The Engineering Remedy: Non-Negative Caruana Hill Climbing
1. Directly optimize ROC AUC (not logloss).
2. Use Non-Negative Greedy Caruana Hill Climbing with fine step sizes ($0.005$ to $0.02$).
3. Anchor stabilization: Initialize with the champion model and only accept additions if:
   $$\Delta \text{AUC}_{\text{ensemble}} > +10^{-6}$$
4. Use trust-region shrinkage: convex blend with high-weight anchor ($0.80 \times \text{Caruana} + 0.20 \times \text{Simplex}$).

---

## 5. The Hallucinated Feature Engineering Trap

### 5.1 The Mechanism of Failure
LLM coding agents excel at writing loops that generate hundreds of interaction features:
- `df['ratio_amount_age'] = df['amount'] / (df['age'] + 1)`
- `df['diff_balance_limit'] = df['balance'] - df['credit_limit']`
- `df['poly_3'] = df['risk'] ** 3`

Without strict feature selection, tree models overfit to spurious random correlations in the 700k training set. Features with low signal-to-noise ratio dilute the split criteria of gradient boosted trees, reducing test generalization.

### 5.2 The Engineering Remedy: Permutation Importance & Invariant Screening
1. Every candidate feature must pass a 5-fold out-of-fold permutation importance test:
   $$\Delta \text{AUC}_{\text{permuted}} < -0.00010$$
2. Correlation screening: drop any new feature with $|\rho| > 0.99$ to existing features unless it captures a non-linear boundary.
3. Keep feature count lean: 15 to 35 high-signal features consistently outperform 200 noisy features.

---

## 6. Summary Comparison Table

| LLM Agent Anti-Pattern | Root Cause | Observable Symptom | Engineering Remedy |
|---|---|---|---|
| **Public LB Overfitting** | Optimizing for 20% test slice feedback | High public LB, catastrophic private shakeup | Dual-Track Protocol (Track A: bounded ascent, Track B: 0% LB feedback) |
| **Collinearity Trap** | Ensembling 5 similar GBDTs ($\rho > 0.99$) | Minimal CV gain, high compute overhead | Multi-Paradigm Ensembling (CatBoost, RealMLP, LM, GNN, GLM) |
| **Transductive Rank Leakage** | Global `rankdata(train + test)` | Inflated CV (+0.005) that collapses on test | Fold-Isolated In-Fold ECDF Projection |
| **Simplex Weight Dilution** | Optimizing logloss instead of ROC AUC | Blending hurts best single model's AUC | Non-Negative Caruana Greedy Hill Climbing + Anchor Weight |
| **Hallucinated Features** | Generating 200 interaction ratios | Tree split dilution, train overfit | Null-importance permutation testing & lean feature sets |

---

## 7. Operational Checklist for Competitive Kaggle Agents

Before any submission is approved:
- [x] **No test concatenation before scaling or ranking.**
- [x] **No hardcoded public leaderboard shifts without trust-region bounding ($\rho \ge 0.999$, $\sigma \le 0.04$).**
- [x] **Ensemble includes at least 3 structurally distinct model families.**
- [x] **Track B candidate has 0% public test information leakage.**
- [x] **250-trial Monte Carlo private split simulation confirms $z \ge 2.0$ and win rate $\ge 65\%$.**
