"""Fixed-weight rank blend promoted for submission.

Weights were chosen on the training out-of-fold scores:
0.80 on the equal rank mix of the v63 fortress and the monya1 34-model
stack, and 0.20 on loop_final. At 0.20 every canonical fold improves.
The same weights are applied to the test ranks.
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
W_FINAL = 0.20


def auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


def rank_u(x: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(x, dtype=np.float64)).rank(method="average", pct=True).to_numpy()


def mix(v63: np.ndarray, monya: np.ndarray, final: np.ndarray) -> np.ndarray:
    base = 0.5 * rank_u(v63) + 0.5 * rank_u(monya)
    return (1.0 - W_FINAL) * base + W_FINAL * rank_u(final)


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
    te_v63 = np.load(MAIN / "scratch/test_v63_neon_track_b.npy")
    te_final = np.load(MAIN / "scratch/loop_final_test.npy")
    for name, arr, n in (
        ("oof_v63", oof_v63, len(y)),
        ("oof_final", oof_final, len(y)),
        ("te_v63", te_v63, len(test)),
        ("te_final", te_final, len(test)),
        ("oof_monya", pack["oof_prob"], len(y)),
        ("te_monya", pack["test_prob"], len(test)),
    ):
        if len(arr) != n or not np.isfinite(arr).all():
            raise SystemExit(f"bad array {name} shape={np.shape(arr)}")

    blended = mix(oof_v63, pack["oof_prob"], oof_final)
    base = 0.5 * rank_u(oof_v63) + 0.5 * rank_u(pack["oof_prob"])
    folds = np.zeros(len(y), dtype=np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        folds[va] = k
    fold_rows = []
    for k in range(5):
        m = folds == k
        b_k, s_k = auc(y[m], base[m]), auc(y[m], blended[m])
        fold_rows.append(
            {
                "fold": k,
                "base_auc": round(b_k, 6),
                "blend_auc": round(s_k, 6),
                "delta_bps": round((s_k - b_k) * 1e4, 2),
            }
        )
        print(f"fold {k} {b_k:.6f} -> {s_k:.6f} {(s_k - b_k) * 1e4:+.2f} bps", flush=True)

    full = auc(y, blended)
    if any(row["delta_bps"] < 0 for row in fold_rows):
        raise SystemExit(f"a fold fell: {fold_rows}")

    test_score = mix(te_v63, pack["test_prob"], te_final)
    out_dir = MAIN / "submissions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "submission_v72_consolidated.csv"
    pd.DataFrame({"id": test["id"].to_numpy(), "is_fraud": test_score}).to_csv(out_file, index=False)

    result = {
        "weight_loop_final": W_FINAL,
        "base_oof_auc": round(auc(y, base), 6),
        "blend_oof_auc": round(full, 6),
        "delta_bps": round((full - auc(y, base)) * 1e4, 2),
        "folds": fold_rows,
        "submission_file": str(out_file),
        "n_rows": int(len(test_score)),
        "test_min": float(test_score.min()),
        "test_max": float(test_score.max()),
    }
    report = Path(__file__).resolve().parents[1] / "reports" / "v72_consolidated_blend.json"
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
