# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Preflight checks before adaptation or judging.

Check failures are collected into a list so a user sees every missing binary, data root, or
environment variable in one pass instead of fixing them one failure at a time.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import config
from .core.spec import BenchmarkAdapter
from .benchmarks.kaggle_bridge import bridge_benches


def check(adapter: BenchmarkAdapter, *, proposer: bool = False, judge: bool = False) -> list[str]:
    """Return human-readable setup failures; an empty list means ready to run."""
    errors: list[str] = []
    bench = adapter.spec.name
    is_bridge = bench in bridge_benches()
    if proposer or (judge and bench != "md" and not is_bridge):
        try:
            config.validate_models(proposer=proposer, judge=(judge and bench != "md" and not is_bridge))
        except ValueError as exc:
            errors.append(str(exc))

    try:
        adapter.substrate.preflight()
    except Exception as exc:
        errors.append(f"substrate {adapter.substrate.name}: {exc}")

    if proposer and config.PROPOSER_BACKEND == "claude_cli" and not shutil.which("claude"):
        errors.append(
            "claude CLI not on PATH (needed because HARNESS2_PROPOSER_BACKEND=claude_cli)"
        )

    base = adapter.base_harness()
    if not base.is_dir():
        errors.append(f"{bench}: base harness missing at {base}")

    try:
        tasks = adapter.tasks("all")
        if not tasks:
            errors.append(f"{bench}: task list is empty")
    except Exception as exc:
        errors.append(f"{bench}: cannot list tasks: {exc}")

    if bench == "md":
        _check_md(adapter, errors)
    elif bench == "jb":
        _check_jb(errors)
    elif bench == "lab":
        _check_lab(errors)
    elif bench.startswith("wb"):
        _check_wb(bench, errors, judge=judge)
    elif is_bridge:
        _check_bridge(adapter, errors)

    return errors


def _check_bridge(adapter: BenchmarkAdapter, errors: list[str]) -> None:
    """Preflight checks for a profile-driven kaggle repo bridge bench."""
    profile_path = adapter.repo_root / "harness2" / "profiles" / f"{adapter.slug}.json"
    if not profile_path.is_file():
        from .benchmarks.kaggle_bridge import PROFILES_DIR

        pkg_profile = PROFILES_DIR / f"{adapter.slug}.json"
        if pkg_profile.is_file():
            profile_path = pkg_profile
        else:
            errors.append(f"{adapter.slug}: missing profile {profile_path}")
    champion_path = adapter.repo_root / "CHAMPION.json"
    if not champion_path.is_file():
        errors.append(f"{adapter.slug}: missing CHAMPION.json at {champion_path}")
    try:
        adapter.profile["score_cmd"]
    except Exception as exc:
        errors.append(f"{adapter.slug}: invalid profile: {exc}")
    try:
        if not adapter.tasks("all"):
            errors.append(f"{adapter.slug}: profile defines no tasks")
    except Exception as exc:
        errors.append(f"{adapter.slug}: cannot enumerate tasks: {exc}")


def require_ready(
    adapter: BenchmarkAdapter, *, proposer: bool = False, judge: bool = False
) -> None:
    """Raise RuntimeError with all collected setup failures if `check` finds any issues."""
    errors = check(adapter, proposer=proposer, judge=judge)
    if errors:
        raise RuntimeError("Preflight check failed:\n- " + "\n- ".join(errors))


def _check_md(adapter: BenchmarkAdapter, errors: list[str]) -> None:
    """Preflight checks for the Misconception Detection (`md` / `qaggle`) benchmark."""
    repo_root = getattr(adapter, "repo_root", Path(__file__).resolve().parents[1])
    champion_path = repo_root / "CHAMPION.json"
    manifest_path = repo_root / "configs" / "context_manifest.json"
    registry_path = repo_root / "configs" / "paradigm_registry.json"
    hygiene_script = repo_root / "tools" / "checks" / "check_context_hygiene.py"

    for label, path in (
        ("CHAMPION.json", champion_path),
        ("configs/context_manifest.json", manifest_path),
        ("configs/paradigm_registry.json", registry_path),
    ):
        if not path.is_file():
            errors.append(f"md: missing required repository file `{label}` at {path}")
            continue
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"md: invalid JSON in `{label}`: {exc}")

    # Verify oracle-leak scanner across evaluation scripts
    try:
        if str(repo_root / "src") not in sys.path:
            sys.path.insert(0, str(repo_root / "src"))
        from qaggle.harness import scan_eval_scripts_for_oracle_leak

        leaks = scan_eval_scripts_for_oracle_leak()
        if leaks:
            errors.append(f"md: oracle-leak scanner detected violations: {leaks[:3]}")
    except Exception as exc:
        errors.append(f"md: failed to run qaggle oracle-leak scanner: {exc}")

    # Verify Context-Rot Hygiene Gate
    if hygiene_script.is_file():
        proc = subprocess.run(
            [sys.executable, str(hygiene_script)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            errors.append(
                f"md: context hygiene check failed: {(proc.stdout or proc.stderr).strip()}"
            )


def _check_jb(errors: list[str]) -> None:
    if not (config.JB_DATA_DIR / "tasks").is_dir():
        errors.append(
            f"jb: tasks missing at {config.JB_DATA_DIR / 'tasks'} "
            "(run `python3 scripts/setup_benchmark.py jb` or set HARNESS2_JB_DATA_DIR)"
        )
    if not shutil.which("libreoffice") and not shutil.which("soffice"):
        errors.append("jb: libreoffice / soffice not on PATH (needed to render Office artifacts)")


def _check_lab(errors: list[str]) -> None:
    for name in ("legal_study.json", "tax_study.json"):
        path = config.LAB_DATA_DIR / name
        if not path.is_file():
            errors.append(
                f"lab: {name} missing at {path} "
                "(export the study JSON from your licensed assessment dataset into HARNESS2_LAB_DATA_DIR)"
            )


def _check_wb(bench: str, errors: list[str], *, judge: bool) -> None:
    if not config.WB_DIR.is_dir():
        errors.append(
            f"{bench}: WorkBuddy repo missing at {config.WB_DIR} "
            "(run `python3 scripts/setup_benchmark.py wb` or set HARNESS2_WB_DIR)"
        )
    if not config.WB_TASKS_DIR.is_dir():
        errors.append(f"{bench}: WorkBuddy tasks missing at {config.WB_TASKS_DIR}")
    if not config.WB_VENV_PY.is_file():
        errors.append(
            f"{bench}: WorkBuddy runner venv missing at {config.WB_VENV_PY} "
            "(run `python3 scripts/setup_benchmark.py wb`)"
        )
    if judge and not shutil.which("docker"):
        errors.append(f"{bench}: docker not on PATH (needed by WorkBuddy task containers)")
