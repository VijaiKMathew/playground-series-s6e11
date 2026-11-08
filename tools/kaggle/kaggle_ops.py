"""Kaggle operations helper.

In this environment, Kaggle operations are primarily performed through the
Kaggle MCP server (`kaggle`):
  - get_competition
  - get_competition_leaderboard
  - download_competition_leaderboard
  - list_competition_data_files
  - download_competition_data_files
  - search_competition_submissions
  - start_competition_submission_upload
  - submit_to_competition
  - list_competition_topics
"""

from __future__ import annotations

import argparse
import shutil
import subprocess

from qaggle.repo import competition


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("leaderboard", "submissions", "mcp-info"))
    args = parser.parse_args(argv)

    if args.command == "mcp-info":
        slug = competition()["slug"]
        print(f"Competition slug: {slug}")
        print("Kaggle MCP tools to use:")
        print("  - kaggle.get_competition_leaderboard")
        print("  - kaggle.search_competition_submissions")
        print("  - kaggle.list_competition_data_files")
        print("  - kaggle.start_competition_submission_upload & submit_to_competition")
        return 0

    binary = shutil.which("kaggle")
    if binary is None:
        print("Kaggle CLI not installed. Use the Kaggle MCP tool directly in the AI environment.")
        return 0

    slug = competition()["slug"]
    if args.command == "leaderboard":
        cmd = [binary, "competitions", "leaderboard", slug, "-s"]
    else:
        cmd = [binary, "competitions", "submissions", slug]
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
