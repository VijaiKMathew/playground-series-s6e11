#!/usr/bin/env python3
"""Live Kaggle leaderboard fetcher and standing analyzer.

Always fetches live data directly from Kaggle (via Kaggle MCP or local kaggle CLI/API)
to inspect real-time rank, top-tier scores, delta to frontier/medals, and leaderboard cutoffs.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def fetch_live_leaderboard_zip(slug: str, target_dir: Path) -> Path | None:
    """Download the latest full leaderboard archive."""
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / f"{slug}.zip"

    kaggle_bin = shutil.which("kaggle")
    if not kaggle_bin:
        # Check standard user local path
        user_local = Path.home() / ".local" / "bin" / "kaggle"
        if user_local.exists():
            kaggle_bin = str(user_local)

    if kaggle_bin:
        cmd = [kaggle_bin, "competitions", "leaderboard", slug, "-d", "-p", str(target_dir)]
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if res.returncode == 0 and zip_path.exists():
            # Unzip archive
            subprocess.run(["unzip", "-o", str(zip_path), "-d", str(target_dir)], check=False, capture_output=True)
            # Find the most recently unpacked csv
            csvs = sorted(glob.glob(str(target_dir / f"{slug}-publicleaderboard-*.csv")), key=os.path.getmtime, reverse=True)
            if csvs:
                return Path(csvs[0])
    return None


def parse_and_report(csv_path: Path, my_team_query: str = "zoro-in-action", top_n: int = 15):
    import pandas as pd

    df = pd.read_csv(csv_path)
    total_teams = len(df)
    now_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    print("=" * 72)
    print(f" LIVE KAGGLE LEADERBOARD WATCH: {csv_path.name}")
    print(f" Updated: {now_utc} | Total Active Teams: {total_teams:,}")
    print("=" * 72)

    # Clean / numeric score
    df["ScoreNum"] = pd.to_numeric(df["Score"], errors="coerce")

    # My team
    match = df[df["TeamName"].str.contains(my_team_query, case=False, na=False)]
    if match.empty:
        # fallback query
        match = df[df["TeamName"].str.contains("zoro|vijai", case=False, na=False)]

    if not match.empty:
        my_row = match.iloc[0]
        rank = int(my_row["Rank"])
        team_name = my_row["TeamName"]
        score = my_row["Score"]
        pct = (rank / total_teams) * 100.0

        top1_score = df.iloc[0]["ScoreNum"]
        top10_score = df.iloc[min(9, total_teams - 1)]["ScoreNum"]
        delta_top1 = top1_score - float(score)
        delta_top10 = top10_score - float(score)

        print("\n🎯 TEAM STANDING:")
        print(f"  Team:        {team_name} (ID: {my_row.get('TeamId', 'N/A')})")
        print(f"  Rank:        #{rank:,} of {total_teams:,} (Top {pct:.2f}%)")
        print(f"  Live Score:  {score}")
        print(f"  Gap to #1:   {delta_top1:+.5f} (vs {top1_score:.5f})")
        print(f"  Gap to Top10:{delta_top10:+.5f} (vs {top10_score:.5f})")
    else:
        print(f"\n⚠️ Team matching '{my_team_query}' not found in leaderboard.")

    print(f"\n🏆 TOP {top_n} LIVE LEADERBOARD:")
    top_slice = df[["Rank", "TeamName", "Score", "LastSubmissionDate"]].head(top_n)
    print(top_slice.to_string(index=False))

    # Benchmark cutoffs
    top1_pct = max(1, int(total_teams * 0.01))
    top5_pct = max(1, int(total_teams * 0.05))
    top10_pct = max(1, int(total_teams * 0.10))
    print("\n📊 TIER CUTOFF THRESHOLDS:")
    print(f"  Top 10 cutoff (Rank 10):  {df.iloc[min(9, total_teams - 1)]['Score']}")
    print(f"  Top 1% cutoff (Rank {top1_pct}):   {df.iloc[top1_pct - 1]['Score']}")
    print(f"  Top 5% cutoff (Rank {top5_pct}):  {df.iloc[top5_pct - 1]['Score']}")
    print(f"  Top 10% cutoff (Rank {top10_pct}): {df.iloc[top10_pct - 1]['Score']}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Live Kaggle Leaderboard Watcher")
    parser.add_argument("--slug", default="playground-series-s6e11", help="Competition slug")
    parser.add_argument("--team", default="zoro-in-action", help="Team name search query")
    parser.add_argument("--top", type=int, default=15, help="Number of top teams to display")
    args = parser.parse_args()

    lb_dir = Path("data/leaderboard")
    csv_file = fetch_live_leaderboard_zip(args.slug, lb_dir)
    if not csv_file:
        # Fallback to newest existing CSV in data/leaderboard
        existing = sorted(glob.glob(str(lb_dir / f"{args.slug}-publicleaderboard-*.csv")), key=os.path.getmtime, reverse=True)
        if existing:
            csv_file = Path(existing[0])
            print("Note: Using latest cached snapshot.")
        else:
            print("Error: Could not retrieve or find leaderboard file.")
            sys.exit(1)

    parse_and_report(csv_file, my_team_query=args.team, top_n=args.top)


if __name__ == "__main__":
    main()
