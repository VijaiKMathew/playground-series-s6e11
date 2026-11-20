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

    # Validate Dual-Track risk-hedging configuration
    dual_tracks = champ.get("dual_track_submissions")
    if dual_tracks:
        for track_name in ["track_a_public_top10", "track_b_private_top10"]:
            if track_name not in dual_tracks:
                problems.append(f"Missing required dual track: {track_name}")
                continue
            t_info = dual_tracks[track_name]
            t_path = root / t_info.get("file", "")
            if not t_path.is_file():
                problems.append(f"Dual track file not found ({track_name}): {t_path}")
                continue
            t_problems = validate_submission_file(t_path)
            if t_problems:
                problems.extend([f"[{track_name}] {tp}" for tp in t_problems])
            t_fp = file_fingerprint(t_path)
            if "bytes" in t_info and t_fp["bytes"] != t_info["bytes"]:
                problems.append(f"[{track_name}] bytes mismatch: {t_fp['bytes']} != {t_info['bytes']}")
            if "sha256" in t_info and t_fp["sha256"] != t_info["sha256"]:
                problems.append(f"[{track_name}] sha256 mismatch")

    return problems


def write_champion(payload: dict) -> None:
    champion_path().write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
