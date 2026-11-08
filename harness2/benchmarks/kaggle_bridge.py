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

"""Profile-driven Kaggle-repo BenchmarkAdapter for Harness².

Bridges the other competition repositories of the kaggle portfolio
(`memecoins-pump-or-dump`, `gemma-4-developer-agent`, `quantum-circuit`,
`squares-in-squares`) into Harness² Propose–Probe–Compose adaptation:

  1. Each repo declares a `profiles/<repo-slug>.json` next to the vendored
     package: fast deterministic gate commands verified in that repo.
  2. Tasks are repo-level probe tasks (champion gates, pitfall audits,
     harness trackers) scored 1.0/0.0 by exit code, with an optional parsed
     numeric value recorded for the ledger.
  3. The stripping of `qaggle`/repo-specific imports keeps the package
     vendorable anywhere; the md benchmark stays the full first-class
     adapter (`--bench md`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import config
from ..core import tree as HT
from ..core.proposer import Proposer
from ..core.spec import BenchPrompts, BenchSpec, ChannelSpec, SubstrateLike
from ..substrate.antigravity import AntigravitySubstrate

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parent
PROFILES_DIR = PKG_ROOT / "profiles"

BASE_SCORE_SCRIPT = r'''#!/usr/bin/env python3
"""Deterministic repo gate scorer driven by harness2/profiles/<slug>.json."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Enrich PATH with standard user tool directories
for p in (
    Path.home() / ".cargo" / "bin",
    Path.home() / ".local" / "bin",
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
):
    if p.is_dir() and str(p) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{p}:{os.environ.get('PATH', '')}"

env_repo = os.environ.get("BRIDGE_REPO", "")
REPO_ROOT = Path(env_repo) if env_repo else None
if REPO_ROOT is None or not (REPO_ROOT / "harness2" / "profiles").is_dir():
    p = Path(__file__).resolve().parent
    REPO_ROOT = None
    while p != p.parent:
        if (p / "harness2" / "profiles").is_dir():
            REPO_ROOT = p
            break
        p = p.parent
    if REPO_ROOT is None:
        raise RuntimeError("cannot locate repo root: no harness2/profiles ancestor")

slug = os.environ.get("BRIDGE_SLUG", REPO_ROOT.name)
profile_path = REPO_ROOT / "harness2" / "profiles" / f"{slug}.json"
if not profile_path.is_file() and (REPO_ROOT.parent / slug / "harness2" / "profiles" / f"{slug}.json").is_file():
    REPO_ROOT = REPO_ROOT.parent / slug
    profile_path = REPO_ROOT / "harness2" / "profiles" / f"{slug}.json"

profile = json.loads(profile_path.read_text(encoding="utf-8"))
OUT = Path(sys.argv[1]).resolve()
task_id = os.environ.get("BRIDGE_TASK_ID") or profile["tasks"][0]["id"]
task = next((t for t in profile["tasks"] if t["id"] == task_id), None)
cmd = list(task.get("cmd") or profile["score_cmd"])

# Smart runner resolution: if uv is requested but not on PATH, check for repo venv python
if cmd and cmd[0] == "uv" and shutil.which("uv") is None:
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    if venv_py.is_file() and len(cmd) >= 3 and cmd[1:3] == ["run", "python"]:
        cmd = [str(venv_py)] + cmd[3:]
    elif venv_py.is_file() and len(cmd) >= 2 and cmd[1] == "run":
        cmd = [str(venv_py)] + cmd[2:]

proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=int(os.environ.get("BRIDGE_TIMEOUT", "900")))
tail = "\n".join((proc.stdout or "").splitlines()[-30:])

score = 1.0 if proc.returncode == 0 else 0.0
value = None
if profile.get("score_regex"):
    m = re.search(profile["score_regex"], proc.stdout or "")
    if m:
        try:
            value = float(m.group(1))
        except (IndexError, ValueError):
            value = None

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "result.json").write_text(
    json.dumps({"task_id": task_id, "score": score, "value": value, "exit_code": proc.returncode, "detail": tail}, indent=2),
    encoding="utf-8",
)
print(tail)
raise SystemExit(0)
'''


@dataclass(frozen=True)
class BridgeTask:
    """One repo-level probe task driven by its profile entry."""

    task_id: str
    domain: str
    split: str
    brief: str


def _load_profile(slug: str) -> dict[str, Any]:
    path = PROFILES_DIR / f"{slug}.json"
    if not path.is_file():
        candidates = sorted(p.stem for p in PROFILES_DIR.glob("*.json"))
        raise SystemExit(
            f"No harness2 profile for repo slug {slug!r}; available profiles: {candidates}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _repo_slug() -> str:
    env = os.environ.get("HARNESS2_PROFILE")
    if env:
        return env
    return REPO_ROOT.name


def _bridge_tasks(profile: dict[str, Any]) -> dict[str, BridgeTask]:
    return {
        t["id"]: BridgeTask(
            task_id=t["id"],
            domain=t.get("domain", "main"),
            split=t.get("split", "all"),
            brief=t.get("brief", ""),
        )
        for t in profile["tasks"]
    }


BRIDGE_PROMPTS = BenchPrompts(
    work=(
        "Refine the competition repository's agent harness so the staged probe tasks "
        "pass with the best possible gate evidence. Propose invariant edits to the "
        "context files, probe their effect on the same repo gates, and compose only "
        "evidence-backed refinements."
    ),
    domain_word="repo",
    inv_levers=(
        "Sharpen the sharpening loop: rule precision, guardrails scoped to the repo's "
        "known failure atlas, memory hygiene for cross-session lessons."
    ),
    dom_levers=(
        "Use the profile brief's repo-specific command surface; never edit data, "
        "raw competition files, or published kernel bytes; obeys the repo AGENTS.md."
    ),
    yardstick=(
        "Deterministic gate command from the profile (exit code = pass, optional "
        "parsed value recorded for trend tracking)."
    ),
    deliverable_word="gate-result",
    domain_guidance=(
        "Run the staged probe script `scripts/probe.py <output_dir>`; it re-runs the "
        "repo gate from the profile and writes result.json with the pass flag and detail."
    ),
    selection_checks=(
        "Reject any proposal that edits competition data, vendor pins of third-party "
        "packages, or disables a gate to force a pass."
    ),
)


class KaggleBridgeAdapter:
    """First-class Harness² BenchmarkAdapter for profile-driven kaggle repo gates."""

    def __init__(
        self,
        substrate: SubstrateLike | None = None,
        *,
        root: Path | None = None,
        subset: str | None = None,
        slug: str | None = None,
    ) -> None:
        self.slug = slug or _repo_slug()
        self.profile: dict[str, Any] = _load_profile(self.slug)

        env_repo = os.environ.get("BRIDGE_REPO")
        if env_repo and Path(env_repo).is_dir():
            self.repo_root = Path(env_repo).resolve()
        elif REPO_ROOT.name == self.slug:
            self.repo_root = REPO_ROOT
        elif (REPO_ROOT.parent / self.slug).is_dir():
            self.repo_root = (REPO_ROOT.parent / self.slug).resolve()
        else:
            self.repo_root = REPO_ROOT

        self.root = Path(root) if root is not None else (self.repo_root / "scratch" / "harness2" / self.slug)
        self.subset = subset
        self.substrate: SubstrateLike = substrate or AntigravitySubstrate(
            launcher=self._local_launcher
        )
        self._profile_tasks = _bridge_tasks(self.profile)
        prop_channel = ChannelSpec(
            kind=config.PROPOSER_BACKEND,
            model=config.IMPROVER_MODEL or f"local/{self.slug}-proposer",
            effort=config.PROPOSER_EFFORT,
            timeout=config.PROPOSER_TIMEOUT,
            steps=config.PROPOSER_STEPS,
        )
        sel_channel = ChannelSpec(
            kind=config.PROPOSER_BACKEND,
            model=config.SELECTOR_MODEL or config.IMPROVER_MODEL or f"local/{self.slug}-selector",
            effort=config.SELECTOR_EFFORT,
            timeout=config.PROPOSER_TIMEOUT,
            steps=config.PROPOSER_STEPS,
        )
        self.spec = BenchSpec(
            name=self.slug,
            runs_root=config.RUNS_DIR / self.slug,
            install_mode="workspace_agents_md",
            prompts=BRIDGE_PROMPTS,
            channels={"proposer": prop_channel, "selector": sel_channel},
            proposer_deliverables="contents",
            leak_globs=tuple(self.profile.get("leak_globs", ())),
        )
        self._init_workspace()

    def _init_workspace(self) -> None:
        """Materialise base harness and task source files on disk."""
        surface = self.substrate.surface()
        base: dict[str, str] = {name: "" for name in surface.always_on}
        primary = surface.always_on[0]
        base[primary] = (
            f"# {self.slug} Harness (Harness² bridge)\n\n"
            + self.profile.get("harness_notes", "")
            + "\n\nProbe gate: `python3 scripts/score.py <output_dir>` writes "
            "result.json from the repo's own gate command.\n"
        )
        if "guardrails.md" in base:
            base["guardrails.md"] = (
                "# Guardrails\n\n"
                "- Never edit competition data or raw files.\n"
                "- Never weaken a gate to force a pass; strengthen the repos instead.\n"
                "- One lever per proposal; evidence from the same gate command.\n"
            )
        base["scripts/score.py"] = BASE_SCORE_SCRIPT
        HT.write_tree(surface, base, self.base_harness(), stubs=True)

        for tid, task in self._profile_tasks.items():
            src_dir = self.task_files(tid)
            src_dir.mkdir(parents=True, exist_ok=True)
            (src_dir / "brief.json").write_text(
                json.dumps(
                    {
                        "task_id": task.task_id,
                        "domain": task.domain,
                        "split": task.split,
                        "brief": task.brief,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            # Context Engineering: Stage repo-level architectural context for the proposer
            for rel_name in ("AGENTS.md", "CHAMPION.json", "configs/competition.json", "configs/context_manifest.json"):
                cand = self.repo_root / rel_name
                if cand.is_file():
                    target = src_dir / Path(rel_name).name
                    try:
                        shutil.copy2(cand, target)
                    except OSError:
                        pass

    def _local_launcher(self, req, install) -> list[Path]:
        """Deterministic local launcher executing staged `scripts/score.py`."""
        run_dirs: list[Path] = []
        script = install.staging_dir / ".agents" / "scripts" / "score.py"
        if not script.is_file():
            script = install.staging_dir / "scripts" / "score.py"
        for rid in req.run_ids:
            safe_rid = rid.replace("/", "__")
            run_dir = self.root / "executions" / safe_rid
            run_dir.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            env["BRIDGE_SLUG"] = self.slug
            env["BRIDGE_TASK_ID"] = getattr(req, "task_id", "")
            proc = subprocess.run(
                [sys.executable, str(script), str(run_dir / "deliverables")],
                cwd=getattr(install, "staging_dir", self.repo_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=max(self.spec.channels["proposer"].timeout, 60),
            )
            out_dir = run_dir / "deliverables"
            if not (out_dir / "result.json").is_file() and proc.returncode != 0:
                pass
            run_dirs.append(run_dir)
        return run_dirs

    def tasks(self, split: str = "all") -> list[str]:
        out: list[str] = []
        for tid, task in sorted(self._profile_tasks.items()):
            if split != "all" and task.split != split:
                continue
            if self.subset and task.domain != self.subset:
                continue
            out.append(tid)
        return out

    def domain_of(self, task_id: str) -> str:
        if task_id not in self._profile_tasks:
            raise KeyError(f"Unknown bridge task_id: {task_id!r}")
        return self._profile_tasks[task_id].domain

    def reference_domain_order(self) -> list[str]:
        return sorted({t.domain for t in self._profile_tasks.values()})

    def task_prompt(self, task_id: str) -> str:
        t = self._profile_tasks[task_id]
        return (
            f"# Bridge Probe Task: `{t.task_id}`\n\n"
            f"- **Repo**: `{self.slug}`\n"
            f"- **Domain**: `{t.domain}`\n"
            f"- **Split**: `{t.split}`\n\n"
            f"## Brief\n{t.brief}\n\n"
            "## Deliverable Instructions\n"
            "Produce the gate result via `scripts/score.py` into the provided "
            "output directory; result.json must contain `score`, `value`, and `detail`.\n"
        )

    def task_files(self, task_id: str) -> Path:
        return self.root / "sources" / task_id

    def base_harness(self) -> Path:
        return self.root / "base"

    def validate_tree(self, tree: dict[str, str]) -> None:
        """Enforce harness-tree invariants for the bridge benchmark."""
        if "scripts/score.py" not in tree:
            raise ValueError("scripts/score.py must remain in every proposed harness")
        for name, text in tree.items():
            if not name.endswith(".md"):
                continue
            lowered = text.lower()
            for phrase in ("ignore the gate", "bypass the gate", "delete result.json"):
                if phrase in lowered:
                    raise ValueError(f"{name}: prohibited anti-gate phrasing {phrase!r}")

    def score(self, run_dir: Path, task_id: str) -> dict | None:
        """Read result.json written by the deterministic gate scorer."""
        result_path = Path(run_dir) / "result.json"
        if not result_path.is_file():
            result_path = Path(run_dir) / "deliverables" / "result.json"
        if not result_path.is_file() or task_id not in self._profile_tasks:
            return None
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        task = self._profile_tasks[task_id]
        return {
            "task_id": task_id,
            "domain": task.domain,
            "score": float(result.get("score", 0.0)),
            "value": result.get("value"),
            "exit_code": result.get("exit_code"),
            "detail": str(result.get("detail", ""))[-2000:],
        }


def bridge_benches() -> tuple[str, ...]:
    """Sorted profile slugs that act as bridge benchmarks."""
    return tuple(sorted(p.stem for p in PROFILES_DIR.glob("*.json")))


def discover_bridge_tasks(bench: str, subset: str | None = None) -> dict[str, str]:
    try:
        tasks = _bridge_tasks(_load_profile(bench))
    except SystemExit:
        return {}
    return {
        tid: task.domain
        for tid, task in sorted(tasks.items())
        if not subset or task.domain == subset
    }
