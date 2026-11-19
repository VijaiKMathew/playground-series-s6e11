"""Stream a file upload to a Kaggle resumable GCS upload URL.

Used in conjunction with the Kaggle MCP tool `start_competition_submission_upload`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def upload_blob(file_path: Path, upload_url: str) -> None:
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    file_size = file_path.stat().st_size
    print(f"Uploading {file_path.name} ({file_size:,} bytes) to Kaggle via curl...")

    # Using curl provides native HTTP/1.1 chunked/streamed PUT support with robust TLS negotiation
    cmd = [
        "curl",
        "-sS",
        "-X", "PUT",
        "-H", f"Content-Length: {file_size}",
        "-H", "Content-Type: text/csv",
        "--upload-file", str(file_path),
        upload_url,
    ]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"curl upload failed with code {res.returncode}: {res.stderr}")
    print("Upload complete via curl.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="File to upload")
    parser.add_argument("--url", type=str, required=True, help="Resumable GCS upload URL from start_competition_submission_upload")
    args = parser.parse_args(argv)

    try:
        upload_blob(args.file, args.url)
        return 0
    except (RuntimeError, FileNotFoundError, OSError) as exc:
        print(f"Error during upload: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
