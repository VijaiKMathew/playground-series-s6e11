"""Stream a file upload to a Kaggle resumable GCS upload URL.

Used in conjunction with the Kaggle MCP tool `start_competition_submission_upload`.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path


def upload_blob(file_path: Path, upload_url: str) -> None:
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    file_size = file_path.stat().st_size
    print(f"Uploading {file_path.name} ({file_size:,} bytes) to Kaggle...")

    with file_path.open("rb") as f:
        req = urllib.request.Request(
            url=upload_url,
            data=f.read(),
            headers={
                "Content-Length": str(file_size),
                "Content-Type": "text/csv",
            },
            method="PUT",
        )
        try:
            with urllib.request.urlopen(req) as resp:
                status = resp.status
                print(f"Upload complete. HTTP status: {status}")
        except urllib.error.HTTPError as exc:
            print(f"Upload failed with HTTP status {exc.code}: {exc.read().decode('utf-8', errors='ignore')}", file=sys.stderr)
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="File to upload")
    parser.add_argument("--url", type=str, required=True, help="Resumable GCS upload URL from start_competition_submission_upload")
    args = parser.parse_args(argv)

    try:
        upload_blob(args.file, args.url)
        return 0
    except Exception as exc:
        print(f"Error during upload: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
