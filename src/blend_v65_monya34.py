"""Fold-safe rank blend of the v63 fortress with the monya1 34-model stack.

The blend weight for each held-out fold is chosen only on the other folds.
The test file uses the median of those weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
MAIN = Path("/Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11")
PACK = Path("/tmp/monya34/monya1_34m_lm_stack.npz")
ALPHAS = np.round(np.linspace(0.0, 1.0, 21), 2)


def auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


def rank_u(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average", pct=True).to_numpy()


def main() -> None:
    train = pd.read_parquet(MAIN / "data/processed/train.parquet", columns=["id", "is_fraud", "fold"])
    test = pd.read_parquet(MAIN / "data/processed/test.parquet", columns=["id"])
    y = train["is_fraud"].to_numpy()
    fold = train["fold"].to_numpy()
    oof = np.load(MAIN / "scratch/oof_v63_neon_track_b.npy")
    te_v63 = np.load(MAIN / "scratch/test_v63_neon_track_b.npy")
    pack = np.load(PACK)
    if not np.array_equal(train["id"].to_numpy(), pack["train_id"]):
        raise SystemExit("train id mismatch")
    if not np.array_equal(test["id"].to_numpy(), pack["test_id"]):
        raise SystemExit("test id mismatch")

    u_oof = rank_u(oof)
    u_m = rank_u(np.asarray(pack["oof_prob"], dtype=np.float64))
    u_te_oof = rank_u(te_v63)
    u_te_m = rank_u(np.asarray(pack["test_prob"], dtype=np.float64))

    blended = np.zeros(len(y), dtype=np.float64)
    chosen = []
    fold_rows = []
    for k in range(5):
        tr = fold != k
        ho = fold == k
        best_a, best_s = 0.0, auc(y[tr], u_oof[tr])
        for a in ALPHAS:
            s = auc(y[tr], (1.0 - a) * u_oof[tr] + a * u_m[tr])
            if s > best_s + 1e-12:
                best_s, best_a = s, float(a)
        blended[ho] = (1.0 - best_a) * u_oof[ho] + best_a * u_m[ho]
        base_k = auc(y[ho], oof[ho])
        blend_k = auc(y[ho], blended[ho])
        chosen.append(best_a)
        fold_rows.append(
            {
                "fold": k,
                "alpha": best_a,
                "base_auc": round(base_k, 6),
                "blend_auc": round(blend_k, 6),
                "delta_bps": round((blend_k - base_k) * 1e4, 2),
            }
        )
        print(f"fold {k} alpha={best_a:.2f} {base_k:.6f} -> {blend_k:.6f} {(blend_k-base_k)*1e4:+.2f} bps", flush=True)

    base = auc(y, oof)
    full = auc(y, blended)
    alpha_test = float(np.median(chosen))
    test_score = (1.0 - alpha_test) * u_te_oof + alpha_test * u_te_m
    out_dir = REPO / "submissions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "submission_v65_monya34_blend.csv"
    pd.DataFrame({"id": test["id"].to_numpy(), "is_fraud": test_score}).to_csv(out_file, index=False)

    result = {
        "base_oof_auc": round(base, 6),
        "blend_oof_auc": round(full, 6),
        "delta_bps": round((full - base) * 1e4, 2),
        "monya_oof_auc": round(auc(y, pack["oof_prob"]), 6),
        "fold_alphas": chosen,
        "test_alpha": alpha_test,
        "folds": fold_rows,
        "submission_file": str(out_file),
        "n_rows": int(len(test_score)),
    }
    report = REPO / "reports" / "v65_monya34_blend.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
