#!/usr/bin/env python3
"""Run the six baselines across selected study pairs and record their inputs/outputs.

Run from the package root. A dry run validates all workflow inputs and prints
the complete command plan without creating files. Actual runs write one log per
stage, a resumability/provenance record, and prediction manifests for the
Figure 3 metric and Figure 4G spatial-distance builders. Optionally, the same
grid can include fresh TransGCN training/inference; those predictions are new
runs, not recovery of the absent manuscript-era checkpoints.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproducibility.source_manifest import build_source_manifest  # noqa: E402


BASELINE_OUTPUTS = {
    "GraphST": ("graphst", "X_true_masked_graphst.csv", "X_pred_masked_graphst.csv"),
    "PASTA": ("pasta", "X_true_masked_pasta.csv", "X_pred_masked_pasta.csv"),
    "Seurat": ("seurat", "X_true_masked_seurat.csv", "X_pred_masked_seurat.csv"),
    "SpaGE": ("spage", "X_true_masked_mnn.csv", "X_pred_masked_mnn.csv"),
    "stPlus": ("stplus", "X_true_stplus.csv", "X_pred_stplus.csv"),
    "Tangram": ("tangram", "X_true_masked_tangram.csv", "X_pred_masked_tangram.csv"),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def runtime_record(rscript_bin: str) -> dict[str, Any]:
    record: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_revision": None,
        "rscript_version": None,
        "nvidia_smi": None,
        "packages": {},
    }
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        record["git_revision"] = result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    try:
        result = subprocess.run([rscript_bin, "--version"], capture_output=True, text=True, check=False)
        record["rscript_version"] = (result.stdout or result.stderr).strip()
    except OSError as error:
        record["rscript_version"] = f"unavailable: {error}"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        record["nvidia_smi"] = result.stdout.strip() if result.returncode == 0 else None
    except OSError:
        pass
    for package in ("anndata", "scanpy", "torch", "torch-geometric", "tangram-sc", "numpy", "pandas"):
        try:
            record["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            record["packages"][package] = None
    return record


def crosswalk_rows() -> dict[str, int]:
    path = ROOT / "data" / "S1_CROSSWALK.tsv"
    result: dict[str, int] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            try:
                row_id = int(row["S1_row"])
            except (TypeError, ValueError):
                continue
            for raw in (row.get("Prepared_workflow_input") or "").split(";"):
                relative = raw.strip().replace("\\", "/").lstrip("./")
                if relative:
                    result[relative.casefold()] = row_id
    return result


def input_record(path: Path, hash_inputs: bool) -> dict[str, Any]:
    record: dict[str, Any] = {"path": package_path(path), "size_bytes": path.stat().st_size}
    if hash_inputs:
        record["sha256"] = sha256(path)
    return record


def load_jobs(
    workflow_names: list[str],
    platform_names: list[str],
    output_root: Path,
    include_transgcn: bool,
    transgcn_device: str,
    transgcn_epochs: int,
    seed: int,
    edge_set: str,
    output_variance: bool,
    hash_inputs: bool,
    hash_outputs: bool,
    python_bin: str,
    rscript_bin: str,
) -> list[dict[str, Any]]:
    s1_by_input = crosswalk_rows()
    jobs: list[dict[str, Any]] = []
    for workflow in workflow_names:
        config_path = ROOT / "workflows" / f"{workflow}.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing workflow config: {config_path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        prepared = config["prepared_inputs"]
        scrna = (config_path.parent / prepared["scrna"]).resolve()
        for platform_name in platform_names:
            spatial_key = "xenium" if platform_name == "xenium" else "visium"
            spatial = (config_path.parent / prepared[spatial_key]).resolve()
            for required in (scrna, spatial, ROOT / "benchmark" / "data" / "pathways.gmt"):
                if not required.is_file():
                    raise FileNotFoundError(f"Missing benchmark input: {required}")
            s1_path = package_path(spatial)
            s1_row = s1_by_input.get(s1_path.casefold())
            if s1_row is None:
                raise ValueError(f"No Supplementary Table 1 crosswalk row for spatial input: {s1_path}")

            pair_dir = output_root / "pairs" / f"{workflow}_{platform_name}"
            baseline_dir = pair_dir / "baselines"
            baseline_command = [
                "bash",
                str(ROOT / "benchmark" / "run_all_baselines.sh"),
                str(spatial),
                str(scrna),
                str(baseline_dir),
            ]
            inputs = [
                config_path,
                scrna,
                spatial,
                ROOT / "benchmark" / "data" / "pathways.gmt",
            ]
            if hash_inputs:
                input_rows = [input_record(path, True) for path in inputs]
            else:
                input_rows = [input_record(path, False) for path in inputs]
            job: dict[str, Any] = {
                "workflow": workflow,
                "tissue": workflow.replace("_", " "),
                "platform_key": platform_name,
                "platform": "Xenium" if platform_name == "xenium" else "Visium HD",
                "s1_row": s1_row,
                "catalogue_entries": config.get("manuscript_catalogue", []),
                "spatial_h5ad": package_path(spatial),
                "scrna_h5ad": package_path(scrna),
                "output_dir": str(pair_dir),
                "inputs": input_rows,
                "stages": [
                    {
                        "name": "six_baseline_methods",
                        "command": baseline_command,
                        "display_command": shlex.join(baseline_command),
                        "environment": {
                            "PYTHON_BIN": python_bin,
                            "RSCRIPT_BIN": rscript_bin,
                            "STPLUS_DEVICE": os.environ.get("STPLUS_DEVICE", "cuda"),
                        },
                        "log_path": str(pair_dir / "logs" / "baselines.log"),
                    }
                ],
                "status": "pending",
            }
            if include_transgcn:
                transgcn_dir = pair_dir / "transgcn"
                command = [
                    python_bin,
                    str(ROOT / "reproducibility" / "run_transgcn.py"),
                    "--workflow", workflow,
                    "--platform", platform_name,
                    "--mode", "LSGO",
                    "--edge-set", edge_set,
                    "--out-dir", str(transgcn_dir),
                    "--device", transgcn_device,
                    "--epochs", str(transgcn_epochs),
                    "--seed", str(seed),
                ]
                if hash_inputs:
                    command.append("--hash-inputs")
                if hash_outputs:
                    command.append("--hash-outputs")
                if output_variance:
                    command.append("--output-variance")
                job["stages"].append(
                    {
                        "name": "transgcn_training_and_inference",
                        "command": command,
                        "display_command": shlex.join(command),
                        "environment": {},
                        "log_path": str(pair_dir / "logs" / "transgcn.log"),
                    }
                )
            jobs.append(job)
    return jobs


def output_record(path: Path, hash_outputs: bool) -> dict[str, Any]:
    record: dict[str, Any] = {"path": package_path(path), "size_bytes": path.stat().st_size}
    if hash_outputs:
        record["sha256"] = sha256(path)
    return record


def prediction_paths(job: dict[str, Any], output_root: Path, include_transgcn: bool) -> list[dict[str, str]]:
    pair_dir = Path(job["output_dir"])
    rows: list[dict[str, str]] = []
    for method, (subdir, truth_name, prediction_name) in BASELINE_OUTPUTS.items():
        method_dir = pair_dir / "baselines" / subdir
        truth = method_dir / truth_name
        prediction = method_dir / prediction_name
        if not truth.is_file() or not prediction.is_file():
            raise FileNotFoundError(f"Missing {method} truth/prediction outputs under {method_dir}")
        rows.append({"method": method, "truth": package_path(truth), "prediction": package_path(prediction)})

    if include_transgcn:
        transgcn_dir = pair_dir / "transgcn"
        true_paths = sorted(transgcn_dir.rglob("X_true_masked_transgcn_extend_*.csv"))
        if len(true_paths) != 1:
            raise ValueError(f"Expected one TransGCN truth CSV under {transgcn_dir}; found {len(true_paths)}")
        true_path = true_paths[0]
        prediction = true_path.with_name(true_path.name.replace("X_true_", "X_pred_", 1))
        if not prediction.is_file():
            raise FileNotFoundError(f"Missing TransGCN prediction file paired with {true_path}")
        rows.append({"method": "TransGCN", "truth": package_path(true_path), "prediction": package_path(prediction)})
    return rows


def write_prediction_manifests(
    jobs: list[dict[str, Any]], output_root: Path, include_transgcn: bool, output_variance: bool
) -> dict[str, str]:
    figure3_rows: list[dict[str, Any]] = []
    figure4g_rows: list[dict[str, Any]] = []
    figure5_rows: list[dict[str, Any]] = []
    for job in jobs:
        rows = prediction_paths(job, output_root, include_transgcn)
        for row in rows:
            base = {
                "workflow": job["workflow"],
                "tissue": job["tissue"],
                "platform": job["platform"],
                "s1_row": job["s1_row"],
                "true_csv": row["truth"],
                "pred_csv": row["prediction"],
            }
            figure3_rows.append({**base, "model": row["method"], "feature_type": "gene"})
            figure4g_rows.append(
                {
                    "workflow": job["workflow"],
                    "tissue": job["tissue"],
                    "platform": job["platform"],
                    "tool": row["method"],
                    "s1_row": job["s1_row"],
                    "spatial_h5ad": job["spatial_h5ad"],
                    "true_csv": row["truth"],
                    "pred_csv": row["prediction"],
                }
            )
            if row["method"] == "TransGCN" and output_variance:
                true_path = Path(row["truth"])
                if not true_path.is_absolute():
                    true_path = ROOT / true_path
                variance = true_path.with_name(
                    true_path.name.replace("X_true_masked_", "X_pred_variance_masked_", 1)
                )
                if not variance.is_file():
                    raise FileNotFoundError(f"Missing TransGCN variance output: {variance}")
                figure5_rows.append(
                    {
                        "workflow": job["workflow"],
                        "platform": job["platform"],
                        "s1_row": job["s1_row"],
                        "truth_csv": row["truth"],
                        "pred_csv": row["prediction"],
                        "variance_csv": package_path(variance),
                    }
                )

    manifests = {
        "figure3_all_gene": output_root / "figure3_fresh_all_gene_manifest.csv",
        "figure4g": output_root / "figure4g_fresh_manifest.csv",
    }
    manifest_specs = (
        (manifests["figure3_all_gene"], figure3_rows, ["workflow", "tissue", "platform", "s1_row", "model", "feature_type", "true_csv", "pred_csv"]),
        (manifests["figure4g"], figure4g_rows, ["workflow", "tissue", "platform", "tool", "s1_row", "spatial_h5ad", "true_csv", "pred_csv"]),
    )
    if figure5_rows:
        manifests["figure5_transgcn_variance"] = output_root / "figure5_fresh_transgcn_variance_manifest.csv"
        manifest_specs += ((manifests["figure5_transgcn_variance"], figure5_rows, ["workflow", "platform", "s1_row", "truth_csv", "pred_csv", "variance_csv"]),)
    for path, rows, fieldnames in manifest_specs:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return {name: package_path(path) for name, path in manifests.items()}


def parse_args() -> argparse.Namespace:
    workflow_names = sorted(path.stem for path in (ROOT / "workflows").glob("*.json"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="New or empty output directory for the study run.")
    parser.add_argument("--workflows", nargs="+", choices=workflow_names, default=workflow_names)
    parser.add_argument("--platforms", nargs="+", choices=("xenium", "visium"), default=("xenium", "visium"))
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--rscript-bin", default="Rscript")
    parser.add_argument("--stplus-device", choices=("cpu", "cuda"), default=os.environ.get("STPLUS_DEVICE", "cuda"))
    parser.add_argument("--include-transgcn", action="store_true", help="Also train/run TransGCN once for each selected pair.")
    parser.add_argument("--device", default="cuda", help="TransGCN device when --include-transgcn is set.")
    parser.add_argument("--epochs", type=int, default=100, help="TransGCN epochs when --include-transgcn is set.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--edge-set", choices=("all", "hpca-cov"), default="all")
    parser.add_argument("--output-variance", action="store_true", help="Save variance for the optional TransGCN stage and build a Figure 5 input manifest.")
    parser.add_argument("--hash-inputs", action="store_true", help="Hash spatial/scRNA files and TransGCN inputs; can take substantial time.")
    parser.add_argument("--hash-outputs", action="store_true", help="Hash every output after the study run; can take substantial time.")
    parser.add_argument("--dry-run", action="store_true", help="Validate selected inputs and print the entire plan without creating files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_dir.expanduser()
    if not output_root.is_absolute():
        output_root = (ROOT / output_root).resolve()
    else:
        output_root = output_root.resolve()
    if output_root == ROOT:
        raise ValueError("The study output directory cannot be the package root.")
    if output_root.exists() and (not output_root.is_dir() or any(output_root.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {output_root}")
    if args.output_variance and not args.include_transgcn:
        raise ValueError("--output-variance requires --include-transgcn")
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")

    jobs = load_jobs(
        list(args.workflows), list(args.platforms), output_root, args.include_transgcn,
        args.device, args.epochs, args.seed, args.edge_set, args.output_variance,
        args.hash_inputs, args.hash_outputs, args.python_bin, args.rscript_bin,
    )
    plan = {
        "output_dir": str(output_root),
        "workflows": list(args.workflows),
        "platforms": list(args.platforms),
        "baseline_methods": list(BASELINE_OUTPUTS),
        "include_transgcn": args.include_transgcn,
        "transgcn_settings": {
            "mode": "LSGO", "edge_set": args.edge_set, "device": args.device,
            "epochs": args.epochs, "seed": args.seed, "output_variance": args.output_variance,
        } if args.include_transgcn else None,
        "jobs": jobs,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    metadata_path = output_root / "benchmark_study_run_metadata.json"
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "created_utc": utc_now(),
        "package_root": str(ROOT),
        "runtime": runtime_record(args.rscript_bin),
        "settings": {key: value for key, value in plan.items() if key != "jobs"},
        "source_snapshot": build_source_manifest(ROOT),
        "hash_inputs": args.hash_inputs,
        "hash_outputs": args.hash_outputs,
        "jobs": jobs,
        "generated_manifests": {},
    }

    def save_record() -> None:
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    save_record()
    for job in metadata["jobs"]:
        pair_dir = Path(job["output_dir"])
        (pair_dir / "logs").mkdir(parents=True, exist_ok=True)
        job["status"] = "running"
        job["started_utc"] = utc_now()
        save_record()
        for stage in job["stages"]:
            log_path = Path(stage["log_path"])
            env = os.environ.copy()
            env.update(stage["environment"])
            env["PYTHON_BIN"] = args.python_bin
            env["RSCRIPT_BIN"] = args.rscript_bin
            env["STPLUS_DEVICE"] = args.stplus_device
            benchmark_project = ROOT / "benchmark"
            env["RENV_PROJECT"] = str(benchmark_project)
            env["R_PROFILE_USER"] = str(benchmark_project / ".Rprofile")
            stage["started_utc"] = utc_now()
            with log_path.open("w", encoding="utf-8") as log:
                log.write("COMMAND: " + stage["display_command"] + "\n")
                log.flush()
                process = subprocess.run(
                    stage["command"], cwd=ROOT, env=env, stdout=log,
                    stderr=subprocess.STDOUT, text=True, check=False,
                )
            stage["return_code"] = process.returncode
            stage["finished_utc"] = utc_now()
            stage["status"] = "complete" if process.returncode == 0 else "failed"
            print(f"{job['workflow']} / {job['platform']}: {stage['name']} -> {stage['status']} (log: {log_path})", flush=True)
            save_record()
            if process.returncode != 0:
                job["status"] = "failed"
                job["finished_utc"] = utc_now()
                metadata["status"] = "failed"
                metadata["failure"] = {"workflow": job["workflow"], "platform": job["platform"], "stage": stage["name"]}
                save_record()
                return process.returncode
        job["status"] = "complete"
        job["finished_utc"] = utc_now()
        save_record()

    try:
        metadata["generated_manifests"] = write_prediction_manifests(
            metadata["jobs"], output_root, args.include_transgcn, args.output_variance
        )
    except (FileNotFoundError, ValueError) as error:
        metadata["status"] = "failed_manifest_assembly"
        metadata["manifest_error"] = str(error)
        save_record()
        print(f"Could not assemble complete prediction manifests: {error}", file=sys.stderr)
        return 1

    outputs = [path for path in output_root.rglob("*") if path.is_file() and path != metadata_path]
    metadata["outputs"] = [output_record(path, args.hash_outputs) for path in sorted(outputs)]
    metadata["next_commands"] = {
        "figure3_metrics": (
            f"python analyses/code/figure3/recompute_figure3_metrics.py --manifest {metadata['generated_manifests']['figure3_all_gene']} "
            f"--root-dir . --output-dir {package_path(output_root / 'figure3_all_gene_metrics')} --hash-inputs"
        ),
        "figure4g_metrics": (
            f"python analyses/code/figure4/build_knn_distance_bench.py --manifest {metadata['generated_manifests']['figure4g']} "
            f"--root-dir . --output-dir {package_path(output_root / 'figure4g_metrics')} --hash-inputs"
        ),
        "figure3_feature_space_note": "The generated manifest marks fresh PASTA outputs as gene-level; this is a new all-gene comparison and is not the manuscript's pathway-level primary PASTA Figure 3 input.",
    }
    if args.include_transgcn:
        metadata["next_commands"]["figure3_plot"] = (
            f"Rscript analyses/code/figure3/results_combined_style_local.R {package_path(output_root / 'figure3_all_gene_metrics')} "
            f"{package_path(output_root / 'figure3_all_gene_metrics/combined_results')}"
        )
        metadata["next_commands"]["figure4g_plot"] = (
            f"Rscript analyses/code/figure4/cell_cluster_vs_perf.R {package_path(output_root / 'figure4g_metrics/per_cell_knn_performance.csv')} "
            f"{package_path(output_root / 'figure4g_metrics/figure4g.png')}"
        )
    if args.output_variance:
        metadata["next_commands"]["figure5_metrics"] = (
            f"python analyses/code/figure5/build_figure5_variance_metrics.py --manifest "
            f"{metadata['generated_manifests']['figure5_transgcn_variance']} --root-dir . "
            f"--output-dir {package_path(output_root / 'figure5_transgcn_metrics')} --hash-inputs"
        )
    metadata["status"] = "complete"
    metadata["finished_utc"] = utc_now()
    save_record()
    print(f"Study run complete. Record: {metadata_path}", flush=True)
    print("Generated manifests: " + json.dumps(metadata["generated_manifests"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
