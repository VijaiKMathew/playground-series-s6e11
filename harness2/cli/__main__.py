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

"""Unified CLI entrypoint for Harness²."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {
        "check": "harness2.cli.check",
        "sweep": "harness2.cli.run_sweep",
        "run_sweep": "harness2.cli.run_sweep",
        "judge": "harness2.cli.judge",
        "report": "harness2.cli.report",
        "bridge": "harness2.cli.bridge",
        "demo": "harness2.cli.demo",
        "setup": "harness2.cli.setup",
    }

    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: python -m harness2.cli <command> [options...]\n")
        print("Available commands:")
        print("  check     Preflight benchmark tasks, model connectivity, and judge")
        print("  sweep     Run an adaptation sweep over tasks and domains")
        print("  judge     Run LLM judge on trajectory transcripts")
        print("  report    Generate summary and evaluation reports from ledgers")
        print("  bridge    Serve endpoint for Vertex AI / Codex adapter")
        print("  demo      Run demonstration adapter and schedule pipeline")
        print("  setup     Configure environment dependencies")
        print("\nRun 'python -m harness2.cli <command> --help' for details on a command.")
        sys.exit(0)

    cmd = argv[0]
    rest = argv[1:]
    if cmd in commands:
        mod_name = commands[cmd]
        import importlib
        mod = importlib.import_module(mod_name)
        if hasattr(mod, "main"):
            mod.main(rest)
        else:
            raise SystemExit(f"Module {mod_name} has no main() function")
    else:
        print(f"Unknown harness2 command: {cmd}", file=sys.stderr)
        print(f"Valid commands: {', '.join(sorted(set(commands.keys())))}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
