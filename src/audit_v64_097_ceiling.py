"""Measure whether ROC-AUC 0.97 is inside the public and private score distributions.

Uses the leak-free v63 Track B out-of-fold scores. Each trial draws a 20/80 split of
the training rows, matching the competition's public/private sizes as closely as the
training set allows, and records both AUCs. No test labels are used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "v64_097_ceiling_audit.json"


def resolve_oof() -> Path:
    name = Path("scratch") / "oof_v63_neon_track_b.npy"
    here = Path(__file__).resolve()
    for base in here.parents:
        candidate = base / name
        if candidate.exists():
            return candidate
    raise SystemExit(f"missing {name} under any parent of {here}")


def resolve_train() -> Path:
    name = Path("data") / "processed" / "train.parquet"
    here = Path(__file__).resolve()
    for base in here.parents:
        candidate = base / name
        if candidate.exists():
            return candidate
    raise SystemExit(f"missing {name} under any parent of {here}")


OOF_PATH = resolve_oof()
TRAIN_PATH = resolve_train()
LB_ZIP = Path("/tmp/s6e11-lb-2026-11-29/playground-series-s6e11.zip")

N_TRIALS = 200
SEED = 42
TARGET = 0.97


def auc(y: np.ndarray, p: np.ndarray) -> float:
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, p))


def main() -> None:
    train = pd.read_parquet(TRAIN_PATH, columns=["is_fraud"])
    y = train["is_fraud"].to_numpy()
    oof = np.load(OOF_PATH).astype(np.float64)
    if len(oof) != len(y):
        raise SystemExit(f"OOF length {len(oof)} != train length {len(y)}")

    full = auc(y, oof)
    n = len(y)
    # Competition test is 299,984 rows: 20% public (~59,997) and 80% private (~239,987).
    n_test = 299_984
    n_pub = 59_997
    n_prv = n_test - n_pub
    rng = np.random.default_rng(SEED)
    pub_scores = np.empty(N_TRIALS, dtype=np.float64)
    prv_scores = np.empty(N_TRIALS, dtype=np.float64)
    for i in range(N_TRIALS):
        draw = rng.choice(n, size=n_test, replace=False)
        pub = draw[:n_pub]
        prv = draw[n_pub:]
        pub_scores[i] = auc(y[pub], oof[pub])
        prv_scores[i] = auc(y[prv], oof[prv])

    def pack(arr: np.ndarray) -> dict:
        return {
            "mean": round(float(arr.mean()), 6),
            "std": round(float(arr.std(ddof=1)), 6),
            "min": round(float(arr.min()), 6),
            "p95": round(float(np.quantile(arr, 0.95)), 6),
            "p99": round(float(np.quantile(arr, 0.99)), 6),
            "max": round(float(arr.max()), 6),
            "n_ge_0.97": int(np.sum(arr >= TARGET)),
            "z_to_0.97": round(float((TARGET - arr.mean()) / arr.std(ddof=1)), 2),
        }

    # Concordant-pair gap on the full training OOF.
    order = np.argsort(oof, kind="mergesort")
    y_sorted = y[order]
    n_pos = float(y.sum())
    n_neg = float(n - n_pos)
    # Mann-Whitney: AUC = (concordant + 0.5 ties) / (n_pos * n_neg)
    # Count positives seen so far while walking ascending scores.
    seen_pos = np.cumsum(y_sorted)
    # Negatives contribute the positives ranked strictly below them, plus half ties.
    # For a continuous score, ties are rare; use rank-based sklearn as the source of truth
    # and report the pair deficit implied by that AUC.
    pair_total = n_pos * n_neg
    concordant = full * pair_total
    need = TARGET * pair_total
    pair_deficit = need - concordant

    lb = pd.read_csv(LB_ZIP)
    score_col = "Score" if "Score" in lb.columns else lb.columns[-1]
    team_col = "TeamName" if "TeamName" in lb.columns else lb.columns[0]
    scores = lb[score_col].astype(float)
    lb = lb.assign(_score=scores).sort_values("_score", ascending=False).reset_index(drop=True)
    ours_idx = lb.index[lb[team_col].astype(str).str.contains("zoro", case=False, na=False)].tolist()
    ours = lb.iloc[ours_idx] if ours_idx else lb.iloc[0:0]

    result = {
        "oof_file": "scratch/oof_v63_neon_track_b.npy",
        "n_train": int(n),
        "n_fraud": int(n_pos),
        "fraud_rate": round(float(y.mean()), 6),
        "leak_free_oof_auc": round(full, 6),
        "public_split_rows": n_pub,
        "private_split_rows": n_prv,
        "n_trials": N_TRIALS,
        "public_auc_under_honest_oof": pack(pub_scores),
        "private_auc_under_honest_oof": pack(prv_scores),
        "pair_total": pair_total,
        "extra_concordant_pairs_to_reach_0.97": round(float(pair_deficit), 1),
        "leaderboard_rows": int(len(lb)),
        "leaderboard_max": round(float(scores.max()), 5),
        "teams_at_or_above_0.97": int((scores >= TARGET).sum()),
        "teams_at_or_above_0.96": int((scores >= 0.96).sum()),
        "our_public_rows": [
            {"rank": int(i) + 1, "team": str(lb.loc[i, team_col]), "score": float(lb.loc[i, score_col])}
            for i in ours_idx
        ],
        "top5": [
            {"rank": i + 1, "team": str(lb.loc[i, team_col]), "score": float(lb.loc[i, score_col])}
            for i in range(5)
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
