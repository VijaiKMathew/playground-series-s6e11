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

"""Run a self-contained adaptation walkthrough without external credentials."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from ..benchmarks.misconception import MisconceptionAdapter, MisconceptionLocalProposer
from ..core.schedule import run_domain
from ..demo import DemoAdapter, DemoProposer


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--bench",
        choices=("demo", "md"),
        default="demo",
        help="demo=signed ledger walkthrough, md=Misconception Detection (Qaggle) walkthrough",
    )
    p.add_argument(
        "--domain",
        default="fractions_ratios",
        help="cohort domain to run when --bench md is selected",
    )
    args = p.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="harness2-demo-") as tmp:
        root = Path(tmp)
        if args.bench == "md":
            adapter = MisconceptionAdapter(root=root, subset=args.domain)
            result = run_domain(
                args.domain,
                adapter.tasks(),
                k=1,
                adapter=adapter,
                prop=MisconceptionLocalProposer(adapter.spec.channels["proposer"]),
                runs_root=root / "runs",
                library_root=root / "libraries",
                modes=("agg", "seq"),
            )
        else:
            adapter = DemoAdapter(root)
            result = run_domain(
                "accounting",
                adapter.tasks(),
                k=1,
                adapter=adapter,
                prop=DemoProposer(adapter.spec.channels["proposer"]),
                runs_root=adapter.spec.runs_root,
                library_root=root / "libraries",
                modes=("agg", "seq"),
            )
        print(json.dumps(result, indent=2))
        return 0 if result["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
