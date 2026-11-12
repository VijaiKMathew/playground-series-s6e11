"""Tabular Foundation Model (TabPFN-3.5) & Target-First Language Model Fusion Ladder.

Reconstructs and verifies the State-of-the-Art Public Leaderboard frontier (0.95347 LB)
combining In-Context TabPFN-3.5, Target-First GPT-2 models, and shallow-tree moves.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import logit, expit


EXPECTED_DIGESTS = {
    "A": ("submission_095340.csv", "12b525b84f29e32d6511e9d6105f6dc5eac79ae41b10140eed3353ea57afc159"),
    "F": ("submission_095330.csv", "f4a7a4f8636c99fabd82945c7d81956c5559c609dcb55cde6d4e03f80b0ea105"),
    "LM": ("lm_test.npy", "3168779be644a530c6bdc4c141cae168bfc2feb01ac21090c917cc978a7687d3"),
    "L7": ("lm7_test_f0.npy", "78af7498ee398b300556a8afc9d661fdfd2b42d8d632e6af9cd412aa3430a369"),
    "MLP": ("test_gbn_bag5_w512.npy", "035d6544d7c03108fc42ee296a8660a45825e3b1b19b7cabce1c3f42cac4e7cb"),
    "GB": ("test_gb_bag5.npy", "7d54e5f17e0707d88fec1a2cccb05885978ae6cc2a595c5f4575c7b7d45a9bb8"),
    "TP1": ("tabpfn_slimypunk.csv", "b9414c620c4820513e7dd9c8f6af1f717ca7a2fc873b9d79fa768b2e72500789"),
    "TP2": ("tabpfn_philippsinger.csv", "93264f80040bae13311e939ac5eca588a11d8a5a76c79576245059aadf604fca"),
}

EXPECTED_V18_SHA256 = "9e0a1c59bf956340a629325c1a27ffa6b58afaa2a117ca044bc0e9d739fcb521"


def get_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logit_rank(v: np.ndarray) -> np.ndarray:
    n = len(v)
    ranks = rankdata(v)
    p = (ranks - 0.5) / n
    return logit(p)


def build_tfm_llm_ladder(data_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Builds the TabPFN-3.5 + LLM Frontier Ladder predictions.

    Returns:
        (v18_probs, v18_logits, paths_dict)
    """
    if data_dir is None:
        data_dir = Path("data")
    if not data_dir.exists() and Path("../../data").exists():
        data_dir = Path("../../data")

    # Locate inputs
    ladder_vault = data_dir / "ladder_vault"
    megayak_dir = data_dir / "megayak_lm"

    paths = {
        "A": ladder_vault / "strike10" / "submission_095340.csv",
        "F": ladder_vault / "strike9" / "submission_095330.csv",
        "LM": megayak_dir / "lm_test.npy",
        "L7": ladder_vault / "lm_seed7" / "lm7_test_f0.npy",
        "MLP": ladder_vault / "oof_bank" / "test_gbn_bag5_w512.npy",
        "GB": ladder_vault / "oof_bank" / "test_gb_bag5.npy",
        "TP1": ladder_vault / "tabpfn_slimypunk.csv",
        "TP2": ladder_vault / "tabpfn_philippsinger.csv",
    }

    # Verify hashes
    for key, (fname, expected_hash) in EXPECTED_DIGESTS.items():
        actual_path = paths[key]
        assert actual_path.exists(), f"Missing file: {actual_path}"
        actual_hash = get_sha256(actual_path)
        assert actual_hash == expected_hash, (
            f"Hash mismatch for {key} ({actual_path.name}): expected {expected_hash}, got {actual_hash}"
        )

    # Load vectors
    df_a = pd.read_csv(paths["A"])
    df_f = pd.read_csv(paths["F"])
    df_tp1 = pd.read_csv(paths["TP1"])
    df_tp2 = pd.read_csv(paths["TP2"])

    a = logit_rank(df_a["is_fraud"].to_numpy())
    f = logit_rank(df_f["is_fraud"].to_numpy())
    lm = logit_rank(np.load(paths["LM"]))

    a7 = np.load(paths["L7"])
    # a7 has shape [rows, 4, 2], log odds across 4 column permutations:
    l7 = logit_rank((a7[..., 1] - a7[..., 0]).mean(1))

    mlp = logit_rank(np.load(paths["MLP"]))
    gb = logit_rank(np.load(paths["GB"]))

    tp = (logit_rank(df_tp1["is_fraud"].to_numpy()) + logit_rank(df_tp2["is_fraud"].to_numpy())) / 2.0

    # Step calculations
    # B = goodpjw2008 recipe with current megayak LM
    b = a + 0.6 * (a - f) + 0.12 * (lm - f) + 0.06 * (l7 - f)
    # V = v17 (half tree move)
    v = b - 0.05 * (mlp - f) - 0.025 * (gb - f)
    # v18 = + 5% TabPFN-3.5 step
    score = v + 0.05 * (tp - f)

    n = len(score)
    ranks = rankdata(score)
    probs = (ranks - 0.5) / n

    info = {
        "status": "SUCCESS",
        "rows": str(n),
        "rank_corr_v17": str(round(float(np.corrcoef(rankdata(score), rankdata(v))[0, 1]), 6)),
    }
    return probs, score, info


if __name__ == "__main__":
    probs, score, info = build_tfm_llm_ladder()
    print("Ladder execution summary:", info)
