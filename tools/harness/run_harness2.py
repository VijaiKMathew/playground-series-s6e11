"""Harness² Runner & Preflight Checker for Playground Series Season 6 Episode 11.

Implements Google Research's Harness² (arXiv:2610.14224) execution harness
configured with Gemini 2.5 Pro / Flash models and the 26-Point DQ Auditor.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

try:
    from qaggle.keys import get_gemini_api_key, get_key_status
    _KEY_MANAGER_AVAILABLE = True
except ImportError:
    _KEY_MANAGER_AVAILABLE = False


def check_harness2_enabled() -> bool:
    """Check if Harness² execution is explicitly enabled."""
    enabled_val = os.getenv("ENABLE_HARNESS2", "").strip().lower()
    return enabled_val in ("1", "true", "yes", "on")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run or setup Harness² for Playground Series S6E11")
    parser.add_argument("--check-only", action="store_true", help="Only run pre-flight authentication check")
    parser.add_argument("--clone", action="store_true", help="Clone google-research/harness2 if not present")
    parser.add_argument("--enable", action="store_true", help="Override and force enable Harness² for this execution")
    parser.add_argument("--sweep", action="store_true", help="Run an adaptation sweep across tasks and domains")
    parser.add_argument("--dry-run", action="store_true", help="Print the exact sweep tasks without executing LLM calls")
    parser.add_argument("--solver-model", type=str, default="vertex/gemini-2.5-pro", help="Harness2 solver model")
    parser.add_argument("--improver-model", type=str, default="vertex/gemini-2.5-pro", help="Harness2 improver model")
    parser.add_argument("--judge-model", type=str, default="gemini-2.5-flash", help="Harness2 26-point DQ judge model")
    return parser.parse_args(argv)


def check_gemini_setup() -> bool:
    print("=" * 78)
    print("  Harness² (Google Research) - Preflight Setup for Playground Series S6E11")
    print("=" * 78)

    api_key = None
    if _KEY_MANAGER_AVAILABLE:
        status = get_key_status()
        if status.get("available"):
            print(
                f"Gemini API Key Pool: {status['total_keys']} keys configured "
                f"(Active: #{int(status['active_index']) + 1})"
            )
            active_key = get_gemini_api_key()
            os.environ["GEMINI_API_KEY"] = active_key
            os.environ["GOOGLE_API_KEY"] = active_key
            api_key = active_key
        else:
            print("Gemini API Key Pool: None active or available in .env")
    else:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        print(f"GEMINI_API_KEY / GOOGLE_API_KEY: {'✓ Configured' if api_key else '✗ Missing'}")

    gcloud_available = shutil.which("gcloud") is not None
    print(f"Google Cloud CLI (`gcloud`): {'✓ Available' if gcloud_available else 'Not installed (Using Google AI Studio API Mode)'}")

    gcp_project = os.getenv("GOOGLE_CLOUD_PROJECT")
    if gcp_project and gcp_project != "your-gcp-project-id":
        print(f"Vertex AI Project: ✓ Active ({gcp_project})")
    else:
        print("Vertex AI Project: Default / Unset (Will fall back to Google AI Studio API)")

    print("-" * 78)
    if api_key:
        print("Preflight check passed: Ready to run Harness² with Gemini models.")
        return True
    else:
        print("Preflight note: Add GEMINI_API_KEY to your environment or .env to run with live Gemini API.")
        return False


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.enable:
        os.environ["ENABLE_HARNESS2"] = "1"

    if args.check_only:
        passed = check_gemini_setup()
        return 0 if passed else 1

    if not check_harness2_enabled():
        print("=" * 78)
        print("  Harness² Guard: Harness² is currently dormant (ENABLE_HARNESS2 not set)")
        print("=" * 78)
        print("To enable Harness² autonomous recursion:")
        print("  1. Export ENABLE_HARNESS2=1 in your environment, or")
        print("  2. Run: python tools/harness/run_harness2.py --enable")
        return 0

    check_gemini_setup()
    harness2_dir = Path(__file__).resolve().parents[2] / "harness2"
    if not harness2_dir.exists():
        print(f"Error: Harness² directory not found at {harness2_dir}")
        return 1

    if args.sweep:
        print("Invoking Harness² adaptation sweep for playground-series-s6e11...")
        cmd = [
            sys.executable,
            "-m",
            "harness2.cli",
            "sweep",
            "--bench",
            "playground-series-s6e11",
            "--substrate",
            "ag",
            "--k",
            "1",
            "--split",
            "all",
        ]
        if args.dry_run:
            cmd.append("--dry-run")
    else:
        print("Invoking Harness² check for playground-series-s6e11 profile...")
        cmd = [
            sys.executable,
            "-m",
            "harness2.cli",
            "check",
            "--bench",
            "playground-series-s6e11",
            "--no-judge",
        ]
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
