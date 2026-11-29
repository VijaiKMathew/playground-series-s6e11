"""Fixed-weight rank blend of the two strongest leak-free members.

0.45 on the monya1 34-model stack and 0.55 on loop_final.
The v63 fortress gets weight 0. At these weights every canonical fold
is above the previous 0.40/0.40/0.20 mix.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

MAIN = Path("/Users/vijaikm/Documents/Other-AI-stuff/3-kaggle/playground-series-s6e11")
PACK = Path("/tmp/monya34/monya1_34m_lm_stack.npz")
W_MONYA = 0.45
W_FINAL = 0.55


def auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


def rank_u(x: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(x, dtype=np.float64)).rank(method="average", pct=True).to_numpy()


def mix(monya: np.ndarray, final: np.ndarray) -> np.ndarray:
    return W_MONYA * rank_u(monya) + W_FINAL * rank_u(final)


def previous(v63: np.ndarray, monya: np.ndarray, final: np.ndarray) -> np.ndarray:
    return 0.40 * rank_u(v63) + 0.40 * rank_u(monya) + 0.20 * rank_u(final)


def main() -> None:
    train = pd.read_parquet(MAIN / "data/processed/train.parquet", columns=["id", "is_fraud"])
    test = pd.read_parquet(MAIN / "data/processed/test.parquet", columns=["id"])
    y = train["is_fraud"].to_numpy()
    pack = np.load(PACK)
    if not np.array_equal(train["id"].to_numpy(), pack["train_id"]):
        raise SystemExit("train id mismatch")
    if not np.array_equal(test["id"].to_numpy(), pack["test_id"]):
        raise SystemExit("test id mismatch")

    oof_v63 = np.load(MAIN / "scratch/oof_v63_neon_track_b.npy")
    oof_final = np.load(MAIN / "scratch/loop_final_oof.npy")
    te_final = np.load(MAIN / "scratch/loop_final_test.npy")
    for name, arr, n in (
        ("oof_v63", oof_v63, len(y)),
        ("oof_final", oof_final, len(y)),
        ("te_final", te_final, len(test)),
        ("oof_monya", pack["oof_prob"], len(y)),
        ("te_monya", pack["test_prob"], len(test)),
    ):
        if len(arr) != n or not np.isfinite(arr).all():
            raise SystemExit(f"bad array {name} shape={np.shape(arr)}")

    blended = mix(pack["oof_prob"], oof_final)
    prior = previous(oof_v63, pack["oof_prob"], oof_final)
    folds = np.zeros(len(y), dtype=np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        folds[va] = k
    fold_rows = []
    for k in range(5):
        m = folds == k
        b_k, s_k = auc(y[m], prior[m]), auc(y[m], blended[m])
        fold_rows.append(
            {
                "fold": k,
                "previous_auc": round(b_k, 6),
                "blend_auc": round(s_k, 6),
                "delta_bps": round((s_k - b_k) * 1e4, 2),
            }
        )
        print(f"fold {k} {b_k:.6f} -> {s_k:.6f} {(s_k - b_k) * 1e4:+.2f} bps", flush=True)

    full = auc(y, blended)
    if any(row["delta_bps"] < 0 for row in fold_rows):
        raise SystemExit(f"a fold fell: {fold_rows}")

    test_score = mix(pack["test_prob"], te_final)
    out_dir = MAIN / "submissions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "submission_v73_monya_loop.csv"
    pd.DataFrame({"id": test["id"].to_numpy(), "is_fraud": test_score}).to_csv(out_file, index=False)

    result = {
        "weight_v63": 0.0,
        "weight_monya": W_MONYA,
        "weight_loop_final": W_FINAL,
        "previous_oof_auc": round(auc(y, prior), 6),
        "blend_oof_auc": round(full, 6),
        "delta_bps": round((full - auc(y, prior)) * 1e4, 2),
        "folds": fold_rows,
        "submission_file": str(out_file),
        "n_rows": int(len(test_score)),
        "test_min": float(test_score.min()),
        "test_max": float(test_score.max()),
    }
    report = Path(__file__).resolve().parents[1] / "reports" / "v73_monya_loop_blend.json"
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
