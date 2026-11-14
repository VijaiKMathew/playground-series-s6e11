# Notebook 4: S6E11 | Autonomous Agent Workflow: Systematic Experiment Loops & Breakthroughs

**Title**: S6E11 | Autonomous Agent Workflow: Systematic Experiment Loops & Breakthroughs  
**Category**: AI Agentic Workflows & Automated Machine Learning  
**Target Medal**: Kaggle Gold / Silver Notebook Medal  
**Target Audience**: Data scientists and developers utilizing Claude Code, Cursor, Copilot, ChatGPT, or Antigravity agents for competitive ML.

### Key Sections
1. **The Philosophy**: Why brute-force Optuna loops cause agents to hallucinate marginal gains and stagnate.
2. **4-Stage Evaluator-Optimizer Architecture**: Baseline Anchor -> Mutation Proposer -> Evaluator-Gater -> Residual Ensembler.
3. **Interactive Testbed**: Fast Polars-powered loading and baseline establishment (5-fold Stratified CV).
4. **Automated Keep/Prune Gate**: Mathematical threshold gating ($\Delta \text{AUC} \ge +0.00005$ across $\ge 4/5$ folds).
5. **Orthogonal Inductive Biases**: Combining shallow trees, regularized linear models, and neural tabular baselines to minimize correlation ($r < 0.95$).
6. **Error Residual Analysis**: Visualizing where models disagree to discover complementary decision boundaries.
7. **Production Agent Prompt Template**: Copy-paste prompt directive to keep coding agents disciplined and productive.
