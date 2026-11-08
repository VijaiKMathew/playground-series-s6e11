"""Submission file validation."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from qaggle.repo import competition, repo_root


def file_fingerprint(path: Path) -> dict:
    path = Path(path)
    size = path.stat().st_size
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            hasher.update(chunk)
    return {"bytes": size, "sha256": hasher.hexdigest()}


def validate_submission_file(path: Path) -> list[str]:
    """Validate submission CSV file schema and row count against competition config."""
    problems: list[str] = []
    if not path.is_file():
        return [f"File not found: {path}"]

    cfg = competition()
    expected_rows = cfg.get("expected_test_rows", 299844)
    id_col = cfg.get("id_column", "id")
    target_col = cfg.get("target_column", "satisfaction")

    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return ["Submission file is empty"]
        if header != [id_col, target_col]:
            problems.append(f"Header mismatch: got {header}, expected {[id_col, target_col]}")

        row_count = 0
        has_nan = False
        for row in reader:
            row_count += 1
            if len(row) != 2:
                problems.append(f"Row {row_count} has {len(row)} columns instead of 2")
                break
            try:
                val = float(row[1])
                if val != val:  # NaN
                    has_nan = True
            except ValueError:
                problems.append(f"Row {row_count} prediction is non-numeric: {row[1]}")
                break

        if has_nan:
            problems.append("Found NaN values in predictions")

        if row_count != expected_rows:
            problems.append(f"Row count mismatch: expected {expected_rows}, got {row_count}")

    return problems
