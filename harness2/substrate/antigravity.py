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

"""AntigravitySubstrate: the Google Antigravity agent framework as a solver substrate.

Carries the c1..c8 surface (ANTIGRAVITY_SURFACE), install modes (workspace_agents_md,
workspace_gemini_md), the `agy` CLI launcher contract, and the transcript.jsonl event-stream
trajectory renderer.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping

from ..core import runmark as RM
from ..core.tree import SurfaceSpec
from .base import Install, Launcher, RunRequest

ANTIGRAVITY_SURFACE = SurfaceSpec(
    name="antigravity",
    always_on=(
        "systemprompt.md",
        "guardrails.md",
        "LongTermMEMORY.md",
        "tool_descriptions/tool_guidance.md",
    ),
    always_on_max=24_000,
    always_on_cap_reason="every token here competes with the agent's own output budget",
    skill_dir="skills",
    skill_name_rule="must_match",
    trigger_hint=(
        "Fix it by adding a trigger line naming `{name}` to systemprompt.md or "
        'guardrails.md, e.g. "When <the situation this skill handles>, load the '
        '`{name}` skill."'
    ),
    autotrigger_file="guardrails.md",
    trigger_line="- When {desc}, load the `{name}` skill.\n",
    subagent_requires_mode=True,
    plugin_dir="plugin",
    hooks_file="hooks.json",
    stubs=(
        (
            "scripts/README.md",
            "<!-- c7: deterministic helpers, run as `python3 scripts/<name>.py`. "
            "Add one by emitting scripts/<name>.py. -->\n",
        ),
        (
            "sub_agents/README.md",
            "<!-- c5: delegated subagents, invoked with the `invoke_subagent` tool. "
            "Add one as sub_agents/<name>/AGENT.md with frontmatter `mode: subagent` and "
            "`description:`. -->\n",
        ),
        (
            "plugin/README.md",
            "<!-- c8: Antigravity plugins and hooks.json lifecycle controls. -->\n",
        ),
        (
            "skills/README.md",
            "<!-- c6: reusable workflows loaded on demand via the `skill` tool. Add one as "
            "skills/<name>/SKILL.md with frontmatter `name:` matching the directory and a "
            "`description:`. -->\n",
        ),
    ),
)


class AntigravitySubstrate:
    """The Google Antigravity (AGY) substrate adapter for Harness²."""

    name = "ag"

    def __init__(self, launcher: Launcher | None = None) -> None:
        self._launcher = launcher

    def surface(self) -> SurfaceSpec:
        return ANTIGRAVITY_SURFACE

    def materialise(
        self, tree_dir: Path, spec, ctx: Mapping[str, str]
    ) -> Install:
        """Stage the editable tree as Antigravity workspace files."""
        staging_dir = Path(tempfile.mkdtemp(prefix="harness2_agy_staging_"))
        fp = RM.fingerprint(tree_dir)

        # 1. Compose always-on markdown (system prompt, guardrails, memory, tools)
        always_on_parts = []
        for rel in ANTIGRAVITY_SURFACE.always_on:
            p = tree_dir / rel
            if p.is_file():
                content = p.read_text(encoding="utf-8")
                always_on_parts.append(f"<!-- {rel} -->\n{content}")
        composed_rules = "\n\n".join(always_on_parts)

        # 2. Write AGENTS.md and GEMINI.md in root
        (staging_dir / "AGENTS.md").write_text(composed_rules, encoding="utf-8")
        (staging_dir / "GEMINI.md").write_text(composed_rules, encoding="utf-8")

        # 3. Mount skills, scripts, and subagents into .agents/
        agents_dir = staging_dir / ".agents"
        agents_dir.mkdir(parents=True, exist_ok=True)

        for component in ("skills", "scripts", "sub_agents", "plugin"):
            src = tree_dir / component
            if src.is_dir():
                dest = agents_dir / component
                shutil.copytree(src, dest, dirs_exist_ok=True)

        hooks_src = tree_dir / "hooks.json"
        if hooks_src.is_file():
            shutil.copy2(hooks_src, agents_dir / "hooks.json")

        for key, val in (ctx or {}).items():
            if key.startswith("file:"):
                rel_dest = key.partition(":")[2].lstrip("/")
                src_path = Path(val)
                if rel_dest and src_path.is_file():
                    target = staging_dir / rel_dest
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_path, target)

        return Install(
            staging_dir=staging_dir,
            fingerprint=fp,
            extras={"install_mode": getattr(spec, "install_mode", "workspace_agents_md")},
        )

    def execute(
        self, task_ref: str, install: Install, run_ids: list[str], timeout: int
    ) -> list[Path]:
        """Execute rollouts via launcher or fallback to native `agy` CLI non-interactive execution."""
        if self._launcher is not None:
            req = RunRequest(task_ref=task_ref, run_ids=tuple(run_ids), timeout=timeout)
            return self._launcher(req, install)

        # Native agy CLI invocation fallback
        agy_bin = shutil.which("agy") or str(Path.home() / ".local" / "bin" / "agy")
        run_dirs = []

        for rid in run_ids:
            safe_rid = rid.replace("/", "__")
            run_dir = install.staging_dir / "runs" / safe_rid
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "agy_exec.log"

            cmd = [
                agy_bin,
                "-p",
                f"Execute the task instructions: {task_ref}",
                "--dangerously-skip-permissions",
                "--print-timeout",
                f"{timeout}s",
            ]

            try:
                with open(log_path, "w", encoding="utf-8") as lf:
                    subprocess.run(
                        cmd,
                        cwd=str(install.staging_dir),
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        timeout=timeout,
                        check=False,
                    )
            except Exception as e:
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(f"\n[Harness2 Execution Exception]: {e}\n")

            run_dirs.append(run_dir)

        return run_dirs

    def read_trajectory(
        self, stream_path: Path, *, obs_trunc: int, max_chars: int, args_trunc: int = 400
    ) -> str:
        """Parse Antigravity JSONL transcript into the shared Harness² trajectory grammar."""
        if not stream_path.exists():
            return ""

        events = []
        try:
            with open(stream_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        src = record.get("source", "")
                        typ = record.get("type", "")
                        content = record.get("content", "")

                        if typ == "USER_INPUT":
                            events.append(f"[USER]: {content[:obs_trunc]}")
                        elif typ == "PLANNER_RESPONSE":
                            calls = record.get("tool_calls", [])
                            if calls:
                                for c in calls:
                                    tname = c.get("name", "unknown")
                                    targs = str(c.get("args", ""))[:args_trunc]
                                    events.append(f"[TOOL_CALL] {tname}({targs})")
                            elif content:
                                events.append(f"[AGENT]: {content[:obs_trunc]}")
                        elif src == "MODEL" and typ != "PLANNER_RESPONSE":
                            events.append(f"[OBSERVATION {typ}]: {content[:obs_trunc]}")
                    except Exception:
                        continue
        except Exception:
            return ""

        rendered = "\n".join(events)
        if len(rendered) > max_chars:
            rendered = rendered[:max_chars] + "\n...[trajectory truncated]..."
        return rendered

    def preflight(self) -> None:
        """Health check for Antigravity substrate."""
        if self._launcher is not None or os.environ.get("HARNESS2_OFFLINE") == "1":
            return
        agy_bin = shutil.which("agy") or (Path.home() / ".local" / "bin" / "agy")
        if not (isinstance(agy_bin, Path) and agy_bin.exists()) and not shutil.which("agy"):
            raise RuntimeError(
                "Antigravity CLI (`agy`) not found. Please ensure `agy` is installed in PATH "
                "or ~/.local/bin/agy, or attach a custom launcher."
            )
