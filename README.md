# Playground Series s6e11

High-performance tabular ML pipeline and multi-paradigm ensembling for **Kaggle Playground Series Season 6, Episode 11** (`playground-series-s6e11`).

- **Solution Writeup:** [`WRITEUP.md`](WRITEUP.md)
- **Interactive Architecture Diagram:** [View Live Diagram](https://vijaikmathew.github.io/playground-series-s6e11/docs/architecture.archify.html)
- **Interactive Showcase:** [View Live Showcase](https://vijaikmathew.github.io/playground-series-s6e11/)

## Architecture Overview (`src/`)

| Component | Role |
|---|---|
| `features.py`, `features_ladder.py`, `features_v59.py` | Feature engineering, ladder interactions, and domain encodings |
| `train_sota_pipeline.py`, `train_v60_gpu_bundle*.py`, `train_v63_private_fortress_models.py` | Multi-paradigm training (GBDTs, TabNet, FT-Transformer, PLR-NN, Bipartite GLM) |
| `opt_rank_weights.py`, `apex_super_consensus.py`, `blend_v73_monya_loop.py` | Rank-averaged ensembling, super-consensus, and dual-track blending |
| `uid_postprocess.py`, `uid_postprocess_v59_clean.py` | Leak-free post-processing and calibration |
| `make_folds.py`, `make_sota_submission.py` | Stratified CV fold generation and submission packaging |

## Quickstart

```bash
# Install dependencies
make setup

# Verify environment, pipeline syntax, and competition config
make all
```
