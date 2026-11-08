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

"""Shared cell construction, namespace resolution, and CLI flag groups."""

from __future__ import annotations

import argparse
from pathlib import Path

from .. import config
from ..core import library as LIB
from ..core import schedule as SCHED
from ..core.spec import BenchmarkAdapter
from ..substrate import AntigravitySubstrate, CodexSubstrate, OpencodeSubstrate

from ..benchmarks.kaggle_bridge import bridge_benches

BENCHES = ("md", "jb", "wb", "lab") + bridge_benches()
WB_SUBSETS = ("office", "web", "code")
MD_SUBSETS = (
    "fractions_ratios",
    "algebra_equations",
    "high_school_radicals",
    "geometry_angles",
    "clean_gate_boundary",
)
ALL_SUBSETS = WB_SUBSETS + MD_SUBSETS
SUBSTRATES = ("ag", "oc", "cx")
SPLITS = ("test", "train", "all")


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


def make_substrate(code: str):
    if code in ("ag", "antigravity"):
        return AntigravitySubstrate()
    if code in ("oc", "opencode"):
        return OpencodeSubstrate()
    if code in ("cx", "codex"):
        return CodexSubstrate()
    raise SystemExit(f"unknown --substrate {code!r}; expected one of {SUBSTRATES}")


def make_adapter(
    bench: str,
    subset: str | None = None,
    substrate: str = "ag",
    split_file: Path | None = None,
) -> BenchmarkAdapter:
    """Construct one of the supported (benchmark, substrate) cells."""
    sub = make_substrate(substrate)
    if bench in ("md", "qaggle"):
        if subset and subset not in MD_SUBSETS:
            raise SystemExit(
                f"--subset for --bench md must be one of {MD_SUBSETS} (or omitted), got {subset!r}"
            )
        from ..benchmarks.misconception import MisconceptionAdapter

        adapter = MisconceptionAdapter(sub, subset=subset)
        if isinstance(sub, AntigravitySubstrate) and sub._launcher is None:
            sub._launcher = adapter._local_launcher
        return adapter

    if bench in bridge_benches():
        from ..benchmarks.kaggle_bridge import KaggleBridgeAdapter

        adapter = KaggleBridgeAdapter(sub, subset=subset, slug=bench)
        if isinstance(sub, AntigravitySubstrate) and sub._launcher is None:
            sub._launcher = adapter._local_launcher
        return adapter

    if subset and bench != "wb":
        raise SystemExit(f"--subset only applies to --bench wb or --bench md (got --bench {bench})")
    if bench == "wb":
        try:
            from ..benchmarks.workbuddy import WbAdapter
        except ModuleNotFoundError as exc:
            raise SystemExit(
                f"WorkBuddy adapter is not installed in this checkout ({exc}); "
                f"use `--bench md` for Misconception Detection."
            )
        return WbAdapter(sub, subset=subset or "office")
    if bench == "jb":
        try:
            from ..benchmarks.jobbench import JobBenchAdapter
        except ModuleNotFoundError as exc:
            raise SystemExit(
                f"JobBench adapter is not installed in this checkout ({exc}); "
                f"use `--bench md` for Misconception Detection."
            )
        return JobBenchAdapter(sub)
    if bench == "lab":
        try:
            from ..benchmarks.lab import LabAdapter
        except ModuleNotFoundError as exc:
            raise SystemExit(
                f"HarveyLabs adapter is not installed in this checkout ({exc}); "
                f"use `--bench md` for Misconception Detection."
            )
        return LabAdapter(sub)
    raise SystemExit(f"unknown --bench {bench!r}; expected one of {BENCHES}")


def runs_root_for(adapter: BenchmarkAdapter) -> Path:
    """Per-cell runs root; wb-<subset> gets its own directory so subsets never share summary.json."""
    name = adapter.spec.name
    return (config.RUNS_DIR / name) if name.startswith("wb-") else adapter.spec.runs_root


def library_root_for(adapter: BenchmarkAdapter, k: int, *, seed: int | None = None) -> Path:
    """Per-cell experience library root."""
    variant = adapter.substrate.name + (f"-s{int(seed)}" if seed is not None else "")
    return LIB.root_for(config.LIBRARY_DIR, benchmark=adapter.spec.name, k=k, variant=variant)


def summary_namespace(adapter: BenchmarkAdapter, k: int, *, seed: int | None = None) -> str:
    """`run_task` writes `summary.json` under the `agg` namespace for both modes."""
    return str(SCHED.Namespace(adapter.spec.name, adapter.substrate.name, "agg", k, seed=seed))


def parse_modes(raw: str) -> tuple[str, ...]:
    """Comma list of mode names -> deduplicated on-disk tokens ('parallel,sequential' -> ('agg','seq'))."""
    try:
        modes = tuple(dict.fromkeys(SCHED.mode_token(s) for s in raw.split(",") if s.strip()))
    except ValueError as exc:
        raise SystemExit(str(exc))
    if not modes:
        raise SystemExit("--modes named no recursion mode")
    return modes


def mode_label(token: str) -> str:
    """On-disk token -> paper-facing mode name."""
    return SCHED.MODE_NAMES.get(token, token)


def csv_list(raw: str) -> tuple[str, ...]:
    return tuple(s.strip() for s in (raw or "").split(",") if s.strip())


def add_cell_args(g) -> None:
    g.add_argument(
        "--bench",
        default="md",
        choices=BENCHES,
        help="md=Misconception Detection (Qaggle S6E10), jb=JobBench, wb=WorkBuddy, lab=HarveyLabs",
    )
    g.add_argument(
        "--subset",
        default=None,
        choices=ALL_SUBSETS,
        help="cohort subset for --bench md or domain subset for --bench wb",
    )
    g.add_argument(
        "--substrate",
        default="ag",
        choices=SUBSTRATES,
        help="ag=Antigravity (Gemini/Qaggle), oc=OpenCode, cx=Codex CLI",
    )


def add_modes_arg(g) -> None:
    g.add_argument(
        "--modes",
        default="parallel,sequential",
        help="comma list of recursion modes: parallel, sequential (or agg, seq)",
    )


def add_run_identity_args(g) -> None:
    g.add_argument("--k", type=int, default=1, help="recursion scale k (R=4k, P=3k)")
    g.add_argument(
        "--seed",
        type=int,
        default=None,
        help="stream-order seed (None = frozen reference order)",
    )
    add_modes_arg(g)
