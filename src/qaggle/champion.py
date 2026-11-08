"""CHAMPION.json: submission tracking and baseline management."""

from __future__ import annotations

import json
from pathlib import Path

from qaggle.package import file_fingerprint, validate_submission_file
from qaggle.repo import repo_root


def champion_path() -> Path:
    return repo_root() / "CHAMPION.json"


def load_champion() -> dict:
    return json.loads(champion_path().read_text(encoding="utf-8"))


def check_champion() -> list[str]:
    root = repo_root()
    champ = load_champion()
    source_path = root / champ["source"]
    problems = validate_submission_file(source_path)
    if problems:
        return problems

    current_fp = file_fingerprint(source_path)
    expected_fp = champ["files"][0]
    if current_fp["bytes"] != expected_fp["bytes"]:
        problems.append(f"Champion bytes mismatch: {current_fp['bytes']} != {expected_fp['bytes']}")
    if current_fp["sha256"] != expected_fp["sha256"]:
        problems.append("Champion sha256 changed")
    return problems


def write_champion(payload: dict) -> None:
    champion_path().write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
