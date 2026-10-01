#!/usr/bin/env python3
"""Rebuild Figure 7A-B marker analyses and plots from packaged inputs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

try:
    from .figure7_inputs import (
        DATASET_SPECS,
        INTERMEDIATE_ROOT,
        PACKAGE_ROOT,
        analyses_r_environment,
        package_relative,
    )
except ImportError:  # direct execution from the package script directory
    from figure7_inputs import (
        DATASET_SPECS,
        INTERMEDIATE_ROOT,
        PACKAGE_ROOT,
        analyses_r_environment,
        package_relative,
    )


HERE = Path(__file__).resolve().parent
PLOT_RANKS = HERE / "marker_gene_celltype_increase.csv"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_rscript(explicit: str | None) -> str:
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        resolved = shutil.which(explicit)
        if resolved:
            return resolved
        raise FileNotFoundError(f"Rscript was not found: {explicit}")

    for name in ("Rscript", "Rscript.exe"):
        resolved = shutil.which(name)
        if resolved:
            return resolved

    candidates: list[Path] = []
    r_home = os.environ.get("R_HOME")
    if r_home:
        candidates.extend(
            [Path(r_home) / "bin" / "Rscript", Path(r_home) / "bin" / "Rscript.exe"]
        )

    if os.name == "nt":
        roots = []
        local_app_data = os.environ.get("LOCALAPPDATA")
        program_files = os.environ.get("ProgramFiles")
        if local_app_data:
            roots.append(Path(local_app_data) / "Programs" / "R")
        if program_files:
            roots.append(Path(program_files) / "R")
        for root in roots:
            if root.is_dir():
                for version_dir in sorted(root.glob("R-*"), reverse=True):
                    candidates.extend(
                        [
                            version_dir / "bin" / "Rscript.exe",
                            version_dir / "bin" / "x64" / "Rscript.exe",
                        ]
                    )

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    raise FileNotFoundError("Rscript is required for Figure 7B; install R and pass --rscript if needed.")


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in ("anndata", "numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def thread_environment(blas_threads: int, workers: int) -> dict[str, str]:
    """Pin native thread pools for stable, non-oversubscribed analysis runs."""
    thread_count = str(blas_threads)
    return {
        "OPENBLAS_NUM_THREADS": thread_count,
        "OMP_NUM_THREADS": thread_count,
        "MKL_NUM_THREADS": thread_count,
        "NUMEXPR_NUM_THREADS": thread_count,
        "LOKY_MAX_CPU_COUNT": str(max(1, workers)),
    }


def r_runtime_report(rscript: str) -> dict[str, Any]:
    expression = (
        "cat('R=', as.character(getRversion()), '\\n', sep=''); "
        "for (p in c('renv','BiocVersion','clusterProfiler','org.Hs.eg.db')) "
        "cat(p, '=', if (requireNamespace(p, quietly=TRUE)) "
        "as.character(packageVersion(p)) else 'missing', '\\n', sep='')"
    )
    environment = os.environ.copy()
    environment.update(analyses_r_environment())
    try:
        result = subprocess.run(
            [rscript, "-e", expression],
            cwd=HERE,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        return {
            "return_code": result.returncode,
            "versions": result.stdout.strip(),
            "stderr": result.stderr.strip() or None,
        }
    except OSError as error:
        return {"return_code": None, "versions": None, "stderr": str(error)}


def input_inventory(paths: list[Path], hash_inputs: bool) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required Figure 7 input is missing: {path}")
        record: dict[str, Any] = {
            "path": package_relative(path),
            "size_bytes": path.stat().st_size,
        }
        if hash_inputs:
            record["sha256"] = sha256(path)
        records.append(record)
    return records


def output_inventory(root: Path, hash_outputs: bool) -> list[dict[str, Any]]:
    records = []
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item.name != "run_record.json"):
        record: dict[str, Any] = {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
        }
        if hash_outputs:
            record["sha256"] = sha256(path)
        records.append(record)
    return records


def build_plan(
    output_dir: Path,
    reference_dir: Path | None,
    intermediate_dir: Path,
    tissues: list[str],
    workers: int,
    rscript: str,
    formats: list[str],
    hash_inputs: bool,
    hash_outputs: bool,
) -> tuple[list[dict[str, Any]], list[Path]]:
    if len(set(tissues)) != len(tissues):
        raise ValueError("Do not repeat tissue names.")
    known = {item["tissue"] for item in DATASET_SPECS}
    unknown = set(tissues).difference(known)
    if unknown:
        raise ValueError(f"Unknown tissue(s): {sorted(unknown)}")

    output_dir = output_dir.expanduser().resolve()
    intermediate_dir = intermediate_dir.expanduser().resolve()
    build_references = reference_dir is None
    references = (output_dir / "reference_h5ads") if build_references else reference_dir.expanduser().resolve()
    figure7a_dir = output_dir / "figure7a"
    figure7b_dir = output_dir / "figure7b"
    plots_dir = output_dir / "plots"
    selected_specs = [spec for spec in DATASET_SPECS if spec["tissue"] in tissues]

    inputs: list[Path] = [PLOT_RANKS]
    for spec in selected_specs:
        tissue_dir = intermediate_dir / spec["intermediate_directory"]
        inputs.extend([tissue_dir / "observed_xenium.h5ad", tissue_dir / "imputed_transgcn.h5ad"])
        if build_references:
            inputs.extend(PACKAGE_ROOT / relative for relative in spec["reference_source_files"])
        else:
            inputs.append(references / spec["reference_filename"])
    if not build_references:
        reference_metadata = references / "reference_build_metadata.json"
        if reference_metadata.is_file():
            inputs.append(reference_metadata)

    commands: list[dict[str, Any]] = []
    if build_references:
        command = [
            sys.executable, str(HERE / "build_marker_reference_h5ads.py"),
            "--output-dir", str(references), "--tissues", *tissues,
        ]
        commands.append({"name": "build_marker_references", "command": command})

    shared_inputs = ["--reference-dir", str(references), "--intermediate-dir", str(intermediate_dir), "--tissues", *tissues]
    commands.extend(
        [
            {
                "name": "figure7a_markers_and_overlap",
                "command": [sys.executable, str(HERE / "compare_scrna_marker_overlap.py"), *shared_inputs, "--output-dir", str(figure7a_dir)],
            },
            {
                "name": "figure7a_plot",
                "command": [sys.executable, str(HERE / "plot_scrna_overlap_7A.py"), "--results-dir", str(figure7a_dir), "--output-dir", str(plots_dir), "--formats", *formats],
            },
            {
                "name": "figure7b_marker_go_analysis",
                "command": [sys.executable, str(HERE / "run_7b_go_marker_comparison.py"), *shared_inputs, "--output-dir", str(figure7b_dir), "--workers", str(workers), "--rscript", rscript],
            },
            {
                "name": "figure7b_plot",
                "command": [sys.executable, str(HERE / "plot_go_term_recovery_7B.py"), "--results-dir", str(figure7b_dir), "--output-dir", str(plots_dir), "--formats", *formats],
            },
        ]
    )
    return commands, inputs


def write_record(path: Path, record: dict[str, Any]) -> None:
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reference-dir", type=Path, help="Use existing built reference H5ADs instead of rebuilding them from the included raw S1 files.")
    parser.add_argument("--intermediate-dir", type=Path, default=INTERMEDIATE_ROOT)
    parser.add_argument("--tissues", nargs="+", choices=[item["tissue"] for item in DATASET_SPECS], default=[item["tissue"] for item in DATASET_SPECS])
    parser.add_argument("--workers", type=int, default=4, help="Parallel GO workers; use 1 for serial execution.")
    parser.add_argument(
        "--blas-threads", type=int, default=1,
        help="Threads per BLAS/OpenMP pool in child stages (default: 1; avoids platform-dependent oversubscription).",
    )
    parser.add_argument("--rscript", help="Rscript executable or full path.")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf"), default=["png", "pdf"])
    parser.add_argument("--hash-inputs", action="store_true", help="Hash the raw and H5AD inputs (multi-gigabyte raw files can take time).")
    parser.add_argument("--hash-outputs", action="store_true", help="Hash all outputs when the pipeline completes.")
    parser.add_argument("--dry-run", action="store_true", help="Preflight inputs and print the exact command plan without writing outputs.")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.blas_threads < 1:
        parser.error("--blas-threads must be at least 1")

    output_dir = args.output_dir.expanduser().resolve()
    rscript = find_rscript(args.rscript)
    commands, input_paths = build_plan(
        output_dir=output_dir,
        reference_dir=args.reference_dir,
        intermediate_dir=args.intermediate_dir,
        tissues=args.tissues,
        workers=args.workers,
        rscript=rscript,
        formats=args.formats,
        hash_inputs=args.hash_inputs,
        hash_outputs=args.hash_outputs,
    )
    inputs = input_inventory(input_paths, args.hash_inputs)
    if not args.dry_run and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")

    plan = {
        "output_dir": str(output_dir),
        "reference_strategy": "build_from_bundled_S1_raw_data" if args.reference_dir is None else "use_existing_reference_h5ads",
        "tissues": args.tissues,
        "inputs": inputs,
        "commands": commands,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "analysis": "Figure 7A-B end-to-end reproduction",
        "status": "running",
        "started_utc": utc_now(),
        "finished_utc": None,
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "python_packages": package_versions(),
            "rscript": rscript,
            "r_package_versions": r_runtime_report(rscript),
            "thread_environment": thread_environment(args.blas_threads, args.workers),
        },
        "git_revision": None,
        "source_manifest": None,
        "hash_inputs": args.hash_inputs,
        "hash_outputs": args.hash_outputs,
        **plan,
        "stages": [],
    }
    try:
        try:
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=PACKAGE_ROOT,
                check=True, capture_output=True, text=True,
            ).stdout.strip()
            record["git_revision"] = revision
        except (OSError, subprocess.CalledProcessError):
            record["git_revision"] = None

        sys.path.insert(0, str(PACKAGE_ROOT))
        from reproducibility.source_manifest import build_source_manifest

        manifest = build_source_manifest(PACKAGE_ROOT)
        record["source_manifest"] = {
            "tree_sha256": manifest["tree_sha256"],
            "file_count": manifest["file_count"],
        }
        record_path = output_dir / "run_record.json"
        write_record(record_path, record)
        environment = os.environ.copy()
        environment["MPLBACKEND"] = "Agg"
        environment.setdefault("PYTHONHASHSEED", "0")
        environment.update(thread_environment(args.blas_threads, args.workers))
        environment.update(analyses_r_environment())
        log_path = output_dir / "pipeline.log"
        for stage in commands:
            stage_record = {
                "name": stage["name"],
                "command": stage["command"],
                "status": "running",
                "started_utc": utc_now(),
                "finished_utc": None,
            }
            record["stages"].append(stage_record)
            write_record(record_path, record)
            print(f"[{stage['name']}] running; log: {log_path}", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\n[{stage_record['started_utc']}] {stage['name']}\n")
                log.write(json.dumps(stage["command"]) + "\n")
                log.flush()
                try:
                    subprocess.run(
                        stage["command"], cwd=PACKAGE_ROOT, env=environment,
                        stdout=log, stderr=subprocess.STDOUT, check=True,
                    )
                except subprocess.CalledProcessError as error:
                    stage_record["status"] = "failed"
                    stage_record["return_code"] = error.returncode
                    stage_record["finished_utc"] = utc_now()
                    raise
            stage_record["status"] = "complete"
            stage_record["finished_utc"] = utc_now()
            write_record(record_path, record)

        record["status"] = "complete"
        record["finished_utc"] = utc_now()
        record["outputs"] = output_inventory(output_dir, args.hash_outputs)
        write_record(record_path, record)
        print(f"Figure 7A-B complete: {output_dir}", flush=True)
        return 0
    except KeyboardInterrupt:
        record["status"] = "interrupted"
        record["finished_utc"] = utc_now()
        record["error"] = "KeyboardInterrupt: interrupted by the user or job controller"
        if record["stages"] and record["stages"][-1]["status"] == "running":
            record["stages"][-1]["status"] = "interrupted"
            record["stages"][-1]["finished_utc"] = utc_now()
        if output_dir.exists():
            write_record(output_dir / "run_record.json", record)
        raise
    except Exception as error:
        record["status"] = "failed"
        record["finished_utc"] = utc_now()
        record["error"] = f"{type(error).__name__}: {error}"
        if output_dir.exists():
            write_record(output_dir / "run_record.json", record)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
