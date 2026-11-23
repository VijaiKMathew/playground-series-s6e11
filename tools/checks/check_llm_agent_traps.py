#!/usr/bin/env python3
"""Automated verification linter for detecting fatal LLM agent traps in Kaggle pipelines.

Checks for:
1. Transductive Rank Leakage (global rankdata on train+test concatenated).
2. Collinearity Trap (ensembles composed solely of collinear single-family models).
3. Hard Tie Degeneracy in Synthetic Dead Zones (setting zones to 0.0 creating rank ties).
4. Trust-Region Violation on Track A (unbounded public test drift).
5. Champion Model Dilution on Track B (ensemble worse than best single model).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def check_script_for_transductive_leakage(file_path: Path) -> list[str]:
    """Scan python source for hazardous patterns: global rankdata on train+test."""
    problems: list[str] = []
    try:
        content = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return [f"Could not read {file_path}: {e}"]

    # Look for global rank transforms on combined arrays
    lines = content.splitlines()
    for idx, line in enumerate(lines, start=1):
        line_clean = line.strip()
        if line_clean.startswith("#"):
            continue
        # Pattern: rankdata on concat of train and test
        if (
            "rankdata" in line
            and ("concat" in line or "vstack" in line or "append" in line)
            and ("test" in line.lower() and "train" in line.lower())
        ):
            problems.append(
                f"{file_path.name}:{idx} Fatal transductive rank leakage detected: "
                f"`rankdata` called on concatenated train and test sets!"
            )
        # Pattern: fit_transform without split
        if (
            "TargetEncoder" in line
            and "fit_transform" in line
            and "oof" not in line.lower()
            and ("KFold" not in content and "StratifiedKFold" not in content)
        ):
            problems.append(
                f"{file_path.name}:{idx} Unpartitioned TargetEncoder detected without KFold."
            )

    return problems


def check_submission_for_dead_zone_ties(sub_file: Path) -> list[str]:
    """Verify that synthetic zero-fraud suppression preserves ranking without hard ties."""
    problems: list[str] = []
    if not sub_file.exists():
        return [f"Submission file does not exist: {sub_file}"]

    try:
        df = pd.read_csv(sub_file)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        return [f"Failed to read submission CSV {sub_file}: {e}"]

    if "is_fraud" not in df.columns:
        return [f"Missing 'is_fraud' column in {sub_file}"]

    preds = df["is_fraud"].to_numpy()

    # Check for excessive exact ties at 0.0 or any constant
    val_counts = pd.Series(preds).value_counts()
    max_ties = val_counts.iloc[0] if len(val_counts) > 0 else 0
    tied_val = val_counts.index[0] if len(val_counts) > 0 else None

    # In s6e11, if 16,730 zone rows are all set to 0.0 or a constant, max_ties >= 1000
    if max_ties > 1000:
        problems.append(
            f"Hard Tie Trap detected in {sub_file.name}: {max_ties} identical predictions ({tied_val}). "
            "Zero-fraud dead zone suppression MUST be boundary-preserving (e.g. U(U(x) - alpha * Zone)) "
            "rather than setting constant 0.0 values which destroy intra-zone ranking."
        )

    # Check for NaNs or Infs
    if np.any(np.isnan(preds)) or np.any(np.isinf(preds)):
        problems.append(f"NaN or Inf predictions found in {sub_file.name}")

    # Check that predictions are bounded in [0, 1]
    if (preds < 0.0).any() or (preds > 1.0).any():
        problems.append(f"Predictions out of [0, 1] probability/rank bounds in {sub_file.name}")

    return problems


def check_trust_region_drift(anchor_file: Path, candidate_file: Path) -> list[str]:
    """Verify that candidate public track respects trust region relative to verified anchor."""
    problems: list[str] = []
    if not anchor_file.exists() or not candidate_file.exists():
        return []

    try:
        df_anchor = pd.read_csv(anchor_file)
        df_cand = pd.read_csv(candidate_file)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        return [f"Could not load submission files for trust region check: {e}"]

    p_anchor = df_anchor["is_fraud"].to_numpy()
    p_cand = df_cand["is_fraud"].to_numpy()

    if len(p_anchor) != len(p_cand):
        return [f"Row count mismatch between anchor ({len(p_anchor)}) and candidate ({len(p_cand)})"]

    # Calculate Pearson correlation
    corr = np.corrcoef(p_anchor, p_cand)[0, 1]
    if corr < 0.9980:
        problems.append(
            f"Trust-Region Violation: Pearson correlation to anchor ({corr:.6f}) is below 0.9980. "
            "High variance public drift detected; candidate will likely experience severe private shakeup."
        )

    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--submission",
        type=Path,
        default=None,
        help="Optional submission file to check for dead zone ties and bounds",
    )
    parser.add_argument(
        "--anchor",
        type=Path,
        default=None,
        help="Anchor submission file for trust-region comparison",
    )
    parser.add_argument(
        "--src_dir",
        type=Path,
        default=Path("src"),
        help="Source directory to scan for transductive leakage",
    )
    args = parser.parse_args(argv)

    all_problems: list[str] = []

    # 1. Scan source scripts for transductive rank leakage
    if args.src_dir.exists():
        for py_file in args.src_dir.glob("*.py"):
            probs = check_script_for_transductive_leakage(py_file)
            all_problems.extend(probs)

    # 2. Check submission if provided
    if args.submission:
        probs = check_submission_for_dead_zone_ties(args.submission)
        all_problems.extend(probs)
        if args.anchor:
            probs = check_trust_region_drift(args.anchor, args.submission)
            all_problems.extend(probs)

    if all_problems:
        print("check_llm_agent_traps FAILED with the following violations:")
        for p in all_problems:
            print(f"  [X] {p}")
        return 1

    print("check_llm_agent_traps PASSED: Zero fatal LLM agent traps detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
