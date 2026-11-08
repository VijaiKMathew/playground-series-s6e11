"""Guarded CSV submission helper.

Validates the submission CSV file before submitting.
Submissions are performed using the Kaggle MCP toolsuite:
  1. Validate file format with `tools/checks/check_submission.py`
  2. Call Kaggle MCP `start_competition_submission_upload`
  3. Upload bytes using `tools/kaggle/upload_blob.py --file <path> --url <url>`
  4. Call Kaggle MCP `submit_to_competition` with returned token
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from qaggle.package import validate_submission_file
from qaggle.repo import competition, repo_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="Submission CSV to validate and upload")
    parser.add_argument("-m", "--message", type=str, default="", help="Submission description")
    parser.add_argument("--dry-run", action="store_true", help="Validate only, do not submit")
    args = parser.parse_args(argv)

    target = args.file if args.file.is_absolute() else repo_root() / args.file
    problems = validate_submission_file(target)
    if problems:
        print(f"Validation FAILED for {target}:")
        for p in problems:
            print(f"  - {p}")
        return 1

    print(f"Validation OK: {target}")
    if args.dry_run or not args.message:
        print("Dry run / validation check complete. Ready for Kaggle MCP submission.")
        return 0

    # If kaggle CLI happens to be installed as fallback:
    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin:
        slug = competition()["slug"]
        print(f"Submitting via Kaggle CLI fallback ({slug})...")
        cmd = [kaggle_bin, "competitions", "submit", "-c", slug, "-f", str(target), "-m", args.message]
        return subprocess.run(cmd).returncode
    else:
        print("Notice: Kaggle CLI binary not found. Use Kaggle MCP tools to submit:")
        print("  1. call_mcp_tool -> start_competition_submission_upload")
        print(f"  2. python tools/kaggle/upload_blob.py --file {target} --url <create_url>")
        print("  3. call_mcp_tool -> submit_to_competition (token=<token>, submissionDescription=<message>)")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
