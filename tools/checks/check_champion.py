"""Validate current CHAMPION.json configuration and file existence."""

from __future__ import annotations

import argparse

from qaggle.champion import check_champion, load_champion


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args(argv)

    champ = load_champion()
    problems = check_champion()
    if problems:
        print("check_champion FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1

    print(f"check_champion OK: {champ['label']} ({champ['source']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
