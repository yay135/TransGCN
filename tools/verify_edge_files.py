#!/usr/bin/env python3
"""Verify or regenerate SHA-256 checksums for bundled edge resources."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EDGE_DIR = ROOT / "edges"
MANIFEST = ROOT / "SHA256SUMS.txt"
CHUNK_SIZE = 8 * 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def expected_lines() -> list[str]:
    files = sorted(path for path in EDGE_DIR.iterdir() if path.is_file())
    return [f"{sha256(path)}  edges/{path.name}" for path in files]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Regenerate SHA256SUMS.txt from the bundled edge files.",
    )
    args = parser.parse_args()

    actual = expected_lines()
    if args.write:
        MANIFEST.write_text("\n".join(actual) + "\n", encoding="utf-8")
        print(f"Wrote {MANIFEST}")
        return 0

    if not MANIFEST.is_file():
        print(f"Missing checksum manifest: {MANIFEST}")
        return 1
    expected = MANIFEST.read_text(encoding="utf-8").splitlines()
    if actual != expected:
        print("Edge checksum verification failed.")
        for line in actual:
            if line not in expected:
                print(f"  mismatch or unrecorded: {line}")
        return 1
    print(f"Verified {len(actual)} edge files against SHA256SUMS.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
