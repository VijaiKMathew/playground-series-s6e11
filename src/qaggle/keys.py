"""Secure API key rotation and rate-limiting manager for Gemini API keys.

Guards:
- Never prints or logs raw key values.
- Rotates across GEMINI_API_KEY_1, GEMINI_API_KEY_2, GEMINI_API_KEY_3 on demand or upon 429 rate limit.
- Enforces request throttling to strictly respect quota limits.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from qaggle.repo import repo_root

_KEY_INDEX = 0
_LAST_REQUEST_TIME = 0.0
_MIN_REQUEST_INTERVAL = 1.0  # Safe 1 req/sec throttle to stay strictly within rate limits


def _load_env_keys() -> list[str]:
    keys = []
    env_path = repo_root() / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k.startswith("GEMINI_API_KEY") and v:
                    keys.append(v)

    # Fallback to os.environ
    if not keys:
        for idx in range(1, 10):
            val = os.getenv(f"GEMINI_API_KEY_{idx}") or (os.getenv("GEMINI_API_KEY") if idx == 1 else None)
            if val:
                keys.append(val)

    return keys


def get_gemini_api_key() -> str:
    """Get the currently active Gemini API key."""
    global _KEY_INDEX
    keys = _load_env_keys()
    if not keys:
        raise ValueError("No Gemini API keys found in .env or environment")
    _KEY_INDEX = _KEY_INDEX % len(keys)
    return keys[_KEY_INDEX]


def rotate_gemini_key() -> int:
    """Rotate to the next available Gemini API key index."""
    global _KEY_INDEX
    keys = _load_env_keys()
    if not keys:
        raise ValueError("No Gemini API keys found in .env or environment")
    _KEY_INDEX = (_KEY_INDEX + 1) % len(keys)
    # Also set standard GEMINI_API_KEY in os.environ for SDKs
    os.environ["GEMINI_API_KEY"] = keys[_KEY_INDEX]
    return _KEY_INDEX


def throttle_request(interval: float = _MIN_REQUEST_INTERVAL) -> None:
    """Throttle API requests to prevent bursting and stay inside safe rate limits."""
    global _LAST_REQUEST_TIME
    now = time.monotonic()
    elapsed = now - _LAST_REQUEST_TIME
    if elapsed < interval:
        time.sleep(interval - elapsed)
    _LAST_REQUEST_TIME = time.monotonic()


def get_key_status() -> dict:
    """Report safe metadata about available keys without revealing values."""
    keys = _load_env_keys()
    return {
        "total_keys": len(keys),
        "active_index": _KEY_INDEX % max(1, len(keys)),
        "available": bool(keys),
    }
