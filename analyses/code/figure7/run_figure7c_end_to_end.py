#!/usr/bin/env python3
"""Run the complete Figure 7C network reconstruction and plotting workflow."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

try:
    from . import rebuild_tissue_networks as network_runner
except ImportError:  # direct script execution
    import rebuild_tissue_networks as network_runner


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
NETWORK_SCRIPT = Path(network_runner.__file__).resolve()
PLOT_SCRIPT = Path(__file__).with_name("plot_tissue_network_overlap.py").resolve()
DEFAULT_BULK_PREFIXES = ("edges/HOMO_SAPIENS.tsv", "edges/human_logcounts.csv")
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_record(path: Path, record: dict[str, Any]) -> None:
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def package_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    resolved = (path if path.is_absolute() else root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes the package root: {value}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Required Figure 7C input is missing: {resolved}")
    return resolved


def resolve_inputs(args: argparse.Namespace, root: Path) -> tuple[list[dict[str, Any]], list[Path]]:
    all_records = network_runner.workflow_records(root)
    selected_names = set(args.tissues) if args.tissues else {row["tissue"] for row in all_records}
    available_names = {row["tissue"] for row in all_records}
    missing = selected_names - available_names
    if missing:
        raise ValueError(f"Unknown Figure 7C tissues: {sorted(missing)}")
    records = [row for row in all_records if row["tissue"] in selected_names]
    if not records:
        raise ValueError("No Figure 7C tissue inputs selected")

    paths: list[Path] = []
    for row in records:
        paths.append(package_path(root, row["scrna_path"]))
        paths.append(package_path(root, row["workflow_path"]))

    for raw_prefix in args.bulk_prefixes:
        if Path(raw_prefix).is_absolute():
            raise ValueError(f"Bulk prefixes must be package-relative: {raw_prefix}")
        paths.append(package_path(root, f"{raw_prefix}_genes.txt"))
        for metric in args.metrics:
            paths.append(package_path(root, f"{raw_prefix}{network_runner.BULK_SUFFIX[metric]}"))
    if args.gene_name_cache:
        paths.append(package_path(root, args.gene_name_cache))
    # Preserve first-use order while avoiding duplicate files for repeated options.
    unique_paths = list(dict.fromkeys(paths))
    inventory = [
        {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
        }
        for path in unique_paths
    ]
    return inventory, unique_paths


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    root = args.package_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Package root does not exist: {root}")
    output_dir = args.output_dir.expanduser()
    output_dir = output_dir.resolve() if output_dir.is_absolute() else (root / output_dir).resolve()
    if not output_dir.is_relative_to(root):
        raise ValueError(f"Output directory must be inside the package: {output_dir}")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")

    inputs, _ = resolve_inputs(args, root)
    networks_dir = output_dir / "networks"
    plots_dir = output_dir / "plots"
    network_command = [
        sys.executable,
        str(NETWORK_SCRIPT),
        "--package-root", str(root),
        "--bulk-prefixes", *args.bulk_prefixes,
        "--gene-name-cache", args.gene_name_cache,
        "--out-dir", str(networks_dir),
        "--metrics", *args.metrics,
        "--max-cells", str(args.max_cells),
        "--max-genes", str(args.max_genes),
        "--min-expression-fraction", str(args.min_expression_fraction),
        "--seed", str(args.seed),
        "--top-quantile", str(args.top_quantile),
        "--min-top-threshold", str(args.min_top_threshold),
        "--bottom-quantile", str(args.bottom_quantile),
        "--max-bottom-threshold", str(args.max_bottom_threshold),
        "--rmad-block-size", str(args.rmad_block_size),
    ]
    if args.tissues:
        network_command.extend(["--tissues", *args.tissues])
    if args.no_log2p:
        network_command.append("--no-log2p")

    plot_command = [
        sys.executable,
        str(PLOT_SCRIPT),
        "--summary", str(networks_dir / "tissue_bulk_network_overlap_summary.csv"),
        "--out-dir", str(plots_dir),
    ]
    return {
        "package_root": str(root),
        "output_dir": str(output_dir),
        "tissues": [row["tissue"] for row in network_runner.workflow_records(root) if row["scrna_relative"] in {entry["path"] for entry in inputs}],
        "metrics": args.metrics,
        "parameters": {
            "max_cells": args.max_cells,
            "max_genes": args.max_genes,
            "min_expression_fraction": args.min_expression_fraction,
            "seed": args.seed,
            "top_quantile": args.top_quantile,
            "min_top_threshold": args.min_top_threshold,
            "bottom_quantile": args.bottom_quantile,
            "max_bottom_threshold": args.max_bottom_threshold,
            "rmad_block_size": args.rmad_block_size,
            "log2p": not args.no_log2p,
            "blas_threads": args.blas_threads,
        },
        "bulk_prefixes": args.bulk_prefixes,
        "inputs": inputs,
        "stages": [
            {"name": "rebuild_networks_and_statistics", "command": network_command},
            {"name": "plot_manuscript_panels", "command": plot_command},
        ],
    }


def output_inventory(root: Path, hash_outputs: bool) -> list[dict[str, Any]]:
    records = []
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item.name != "run_record.json"):
        item: dict[str, Any] = {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
        }
        if hash_outputs:
            item["sha256"] = sha256(path)
        records.append(item)
    return records


def run_stage(
    stage: dict[str, Any], cwd: Path, environment: dict[str, str], log_path: Path,
    record: dict[str, Any], record_path: Path,
) -> None:
    stage["status"] = "running"
    stage["started_utc"] = utc_now()
    stage["log"] = log_path.relative_to(Path(record["output_dir"])).as_posix()
    write_record(record_path, record)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            stage["command"],
            cwd=cwd,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        with process.stdout:
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
        return_code = process.wait()
    stage["return_code"] = return_code
    stage["finished_utc"] = utc_now()
    stage["status"] = "complete" if return_code == 0 else "failed"
    write_record(record_path, record)
    if return_code:
        raise subprocess.CalledProcessError(return_code, stage["command"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=PACKAGE_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tissues", nargs="+", help="Default: all seven manuscript tissue workflows")
    parser.add_argument("--bulk-prefixes", nargs="+", default=list(DEFAULT_BULK_PREFIXES))
    parser.add_argument("--gene-name-cache", default="core/ensembl_to_gene_name_cache.json")
    parser.add_argument("--metrics", nargs="+", choices=tuple(network_runner.BULK_SUFFIX), default=["correlation", "covariance", "rmad_inverse"])
    parser.add_argument("--max-cells", type=int, default=50000)
    parser.add_argument("--max-genes", type=int, default=0)
    parser.add_argument("--min-expression-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-quantile", type=float, default=0.95)
    parser.add_argument("--min-top-threshold", type=float, default=0.4)
    parser.add_argument("--bottom-quantile", type=float, default=0.05)
    parser.add_argument("--max-bottom-threshold", type=float, default=0.2)
    parser.add_argument("--rmad-block-size", type=int, default=128)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--hash-inputs", action="store_true")
    parser.add_argument("--hash-outputs", action="store_true")
    parser.add_argument("--no-log2p", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.max_cells < 0 or args.max_genes < 0 or args.blas_threads < 1:
        raise ValueError("Cell/gene limits must be non-negative and BLAS thread count must be positive")
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    output_dir = Path(plan["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    record_path = output_dir / "run_record.json"
    record: dict[str, Any] = {
        "pipeline": "Figure 7C tissue network reconstruction and plotting",
        "status": "running",
        "started_utc": utc_now(),
        "finished_utc": None,
        "command": [str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)],
        "package_root": ".",
        "output_dir": str(output_dir),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: network_runner.software_version(name)
                for name in ("anndata", "numpy", "pandas", "scipy", "matplotlib")
            },
        },
        "source_manifest": None,
        "hash_inputs": args.hash_inputs,
        "hash_outputs": args.hash_outputs,
        **plan,
    }
    # Stage plan is represented separately from completed stage state in the record.
    stage_plan = record.pop("stages")
    record["stage_plan"] = stage_plan
    record["stages"] = []
    try:
        sys.path.insert(0, str(plan["package_root"]))
        from reproducibility.source_manifest import build_source_manifest

        manifest = build_source_manifest(Path(plan["package_root"]))
        record["source_manifest"] = {
            "tree_sha256": manifest["tree_sha256"],
            "file_count": manifest["file_count"],
        }
        input_paths = resolve_inputs(args, Path(plan["package_root"]))[1]
        record["inputs"] = [dict(item) for item in plan["inputs"]]
        write_record(record_path, record)
        if args.hash_inputs:
            for item, path in zip(record["inputs"], input_paths):
                item["sha256"] = sha256(path)
                write_record(record_path, record)

        environment = os.environ.copy()
        environment.setdefault("PYTHONHASHSEED", "0")
        thread_env = {name: str(args.blas_threads) for name in THREAD_VARIABLES}
        environment.update(thread_env)
        record["runtime"]["thread_environment"] = thread_env
        for index, stage_template in enumerate(stage_plan, start=1):
            stage = {**stage_template, "status": "pending"}
            record["stages"].append(stage)
            run_stage(
                stage,
                Path(plan["package_root"]),
                environment,
                output_dir / "logs" / f"{index:02d}_{stage['name']}.log",
                record,
                record_path,
            )
        record["outputs"] = output_inventory(output_dir, args.hash_outputs)
        record["status"] = "complete"
        record["finished_utc"] = utc_now()
        write_record(record_path, record)
        print(f"Figure 7C pipeline complete: {output_dir}")
        return 0
    except Exception as error:
        record["status"] = "failed"
        record["finished_utc"] = utc_now()
        record["error"] = f"{type(error).__name__}: {error}"
        record["outputs"] = output_inventory(output_dir, args.hash_outputs)
        write_record(record_path, record)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
