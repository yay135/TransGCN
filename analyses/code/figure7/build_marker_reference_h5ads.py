#!/usr/bin/env python3
"""Build Figure 7 marker-reference AnnData files from bundled S1 source data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

from figure7_inputs import PACKAGE_ROOT, DATASET_SPECS, package_relative


HERE = Path(__file__).resolve().parent
BUILDERS = {
    "skin_melanoma": HERE / "build_reference_GSE72056.py",
    "ovarian_cancer": HERE / "build_reference_GSE165897.py",
    "colorectal_cancer": HERE / "build_reference_GSE132465.py",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def path_record(path: Path, hash_file: bool) -> dict[str, Any]:
    item: dict[str, Any] = {
        "path": package_relative(path),
        "size_bytes": path.stat().st_size,
    }
    if hash_file:
        item["sha256"] = sha256(path)
    return item


def build_command(tissue: str, output_path: Path, reference_sources: list[Path]) -> list[str]:
    builder = BUILDERS[tissue]
    if tissue == "skin_melanoma":
        return [
            sys.executable, str(builder),
            "--input", str(reference_sources[0]),
            "--output", str(output_path),
            "--dtype", "float32",
        ]
    cell_column = "cell" if tissue == "ovarian_cancer" else "Index"
    return [
        sys.executable, str(builder),
        "--counts", str(reference_sources[0]),
        "--metadata", str(reference_sources[1]),
        "--cell-column", cell_column,
        "--output", str(output_path),
        "--dtype", "int32",
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tissues", nargs="+", choices=[item["tissue"] for item in DATASET_SPECS], default=[item["tissue"] for item in DATASET_SPECS])
    parser.add_argument("--hash-inputs", action="store_true", help="Hash the large raw marker-reference source files.")
    parser.add_argument("--hash-outputs", action="store_true", help="Hash the generated H5AD files.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if len(set(args.tissues)) != len(args.tissues):
        raise ValueError("Do not repeat tissue names.")
    output_dir = args.output_dir.expanduser().resolve()
    plan = []
    for spec in DATASET_SPECS:
        if spec["tissue"] not in args.tissues:
            continue
        output_path = output_dir / spec["reference_filename"]
        sources = [PACKAGE_ROOT / relative for relative in spec["reference_source_files"]]
        missing = [path for path in [BUILDERS[spec["tissue"]], *sources] if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing Figure 7 reference input(s):\n" + "\n".join(map(str, missing)))
        command = build_command(spec["tissue"], output_path, sources)
        plan.append(
            {
                "tissue": spec["tissue"],
                "catalogue_rows": spec["catalogue_rows"],
                "inputs": [path_record(path, args.hash_inputs) for path in sources],
                "output": str(output_path),
                "command": command,
            }
        )
    if args.dry_run:
        print(json.dumps({"output_dir": str(output_dir), "plan": plan}, indent=2))
        return 0

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Reference output directory must be new or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "analysis": "Figure 7A-B marker-reference H5AD preparation",
        "status": "running",
        "started_utc": utc_now(),
        "finished_utc": None,
        "runtime": {"python": sys.version, "platform": platform.platform()},
        "hash_inputs": args.hash_inputs,
        "hash_outputs": args.hash_outputs,
        "plan": plan,
        "outputs": [],
    }
    metadata_path = output_dir / "reference_build_metadata.json"
    metadata_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    try:
        for item in plan:
            subprocess.run(item["command"], cwd=PACKAGE_ROOT, check=True)
            result = Path(item["output"])
            if not result.is_file():
                raise FileNotFoundError(f"Reference builder did not produce {result}")
            record["outputs"].append(path_record(result, args.hash_outputs))
            metadata_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except Exception as error:
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        record["finished_utc"] = utc_now()
        metadata_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        raise

    record["status"] = "complete"
    record["finished_utc"] = utc_now()
    metadata_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Built {len(plan)} marker-reference H5AD file(s) under {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
