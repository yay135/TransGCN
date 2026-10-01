#!/usr/bin/env python3
"""Train TransGCN and reproduce Figure 8A-B for selected workflow/platform pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

try:
    from .sensitivity_common import (
        ROOT, PLATFORM_LABELS, display_path, load_workflow, runtime_record,
        spatial_input, tissue_label, tissue_slug, utc_now, workflow_names, write_json,
        file_record,
    )
except ImportError:  # direct execution: python code/figure8/run_figure8_end_to_end.py
    from sensitivity_common import (
        ROOT, PLATFORM_LABELS, display_path, load_workflow, runtime_record,
        spatial_input, tissue_label, tissue_slug, utc_now, workflow_names, write_json,
        file_record,
    )


PLATFORMS = ("xenium", "visium")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the package TransGCN training workflow, both Figure 8 sensitivity "
            "analyses, and their summary plots. Full defaults run seven tissues x two platforms."
        )
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="New/empty run directory.")
    parser.add_argument("--workflows", nargs="+", choices=workflow_names(), default=workflow_names())
    parser.add_argument("--platforms", nargs="+", choices=PLATFORMS, default=list(PLATFORMS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sample-scale", type=int, default=3)
    parser.add_argument("--max-edges", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-cluster-size", type=int, default=128)
    parser.add_argument("--neighborhood-sizes", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--edge-set", choices=("all", "hpca-cov"), default="all")
    parser.add_argument("--normalize-input", action="store_true")
    parser.add_argument("--hash-inputs", action="store_true")
    parser.add_argument("--hash-outputs", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the plan without training or writing outputs.")
    return parser.parse_args(argv)


def training_command(args: argparse.Namespace, workflow: str, platform: str, run_dir: Path) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "reproducibility" / "run_transgcn.py"),
        "--workflow", workflow,
        "--platform", platform,
        "--mode", "LSGO",
        "--edge-set", args.edge_set,
        "--out-dir", str(run_dir),
        "--device", args.device,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--sample-scale", str(args.sample_scale),
        "--seed", str(args.seed),
        "--max-edges", str(args.max_edges),
    ]
    if args.hash_inputs:
        command.append("--hash-inputs")
    if args.hash_outputs:
        command.append("--hash-outputs")
    return command


def run(command: list[str], cwd: Path, *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    if capture:
        return subprocess.run(command, cwd=cwd, check=True, text=True, capture_output=True)
    return subprocess.run(command, cwd=cwd, check=True, text=True)


def resolve_artifact_dir(run_dir: Path) -> Path:
    metadata_path = run_dir / "run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Training run did not write {metadata_path}.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("return_code") != 0:
        raise RuntimeError(f"TransGCN training failed; inspect {run_dir / 'runner.log'}.")
    artifact = metadata.get("model_artifact_dir")
    if not artifact:
        raise FileNotFoundError(f"No model_artifact_dir was recorded in {metadata_path}.")
    path = Path(artifact)
    path = path if path.is_absolute() else ROOT / path
    if not (path / "spatial_set_transformer.pt").is_file():
        raise FileNotFoundError(f"Recorded checkpoint not found: {path}")
    return path.resolve()


def execute(args: argparse.Namespace) -> Path | None:
    if args.epochs < 1 or args.batch_size < 1 or args.sample_scale < 1:
        raise ValueError("--epochs, --batch-size, and --sample-scale must be positive.")
    if args.max_cluster_size < 8:
        raise ValueError("--max-cluster-size must be >= 8.")
    if len(set(args.workflows)) != len(args.workflows) or len(set(args.platforms)) != len(args.platforms):
        raise ValueError("Do not repeat workflow or platform names.")
    if len(set(args.neighborhood_sizes)) < 2 or any(size < 8 for size in args.neighborhood_sizes):
        raise ValueError("Use at least two distinct neighborhood sizes, each >= 8.")

    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")

    plan = []
    for workflow in args.workflows:
        config, _ = load_workflow(workflow)
        for platform in args.platforms:
            spatial_input(workflow, platform)
            run_dir = output_dir / "model_runs" / f"{workflow}_{platform}"
            plan.append(
                {
                    "workflow": workflow,
                    "tissue": tissue_label(workflow),
                    "catalogue_entries": config.get("manuscript_catalogue", []),
                    "platform": platform,
                    "spatial_input": display_path(spatial_input(workflow, platform)),
                    "training_run_dir": display_path(run_dir),
                    "training_command": training_command(args, workflow, platform, run_dir),
                }
            )

    # Ask the existing runner to preflight every pair, including all prepared
    # inputs and edge resources, before beginning an expensive multi-run job.
    for item in plan:
        dry_command = [*item["training_command"], "--dry-run"]
        result = run(dry_command, ROOT, capture=True)
        item["preflight"] = json.loads(result.stdout)

    if args.dry_run:
        print(json.dumps({"output_dir": str(output_dir), "plan": plan}, indent=2))
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, Any] = {
        "analysis": "End-to-end Figure 8A-B reproduction",
        "started_utc": utc_now(),
        "finished_utc": None,
        "status": "running",
        "runtime": runtime_record(),
        "manuscript_reference": "Figure 8, including the caption on PDF page 33",
        "edge_set": args.edge_set,
        "training": {
            "mode": "LSGO",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "sample_scale": args.sample_scale,
            "seed": args.seed,
        },
        "masking_levels": [10, 20, 30, 50],
        "neighborhood_sizes": args.neighborhood_sizes,
        "pre_normalized_input": not args.normalize_input,
        "input_hashes_calculated": args.hash_inputs,
        "output_hashes_calculated": args.hash_outputs,
        "plan": plan,
        "completed_datasets": [],
        "commands": [],
    }
    metadata_path = output_dir / "figure8_run_metadata.json"
    write_json(metadata_path, records)

    masking_runner = ROOT / "analyses" / "code" / "figure8" / "run_masking_sensitivity.py"
    neighborhood_runner = ROOT / "analyses" / "code" / "figure8" / "run_neighborhood_sensitivity.py"
    mask_plotter = ROOT / "analyses" / "code" / "figure8" / "plot_masking_metrics.py"
    neighborhood_plotter = ROOT / "analyses" / "code" / "figure8" / "plot_neighborhood_sensitivity.py"
    assembler = ROOT / "analyses" / "code" / "figure8" / "assemble_figure8.py"

    try:
        for item in plan:
            workflow = item["workflow"]
            platform = item["platform"]
            model_run_dir = output_dir / "model_runs" / f"{workflow}_{platform}"
            train_cmd = item["training_command"]
            records["commands"].append({"workflow": workflow, "platform": platform, "stage": "train", "argv": train_cmd})
            write_json(metadata_path, records)
            print(f"\n#### Train {workflow} / {platform} ####", flush=True)
            run(train_cmd, ROOT)
            model_dir = resolve_artifact_dir(model_run_dir)

            dataset_dir = f"{tissue_slug(workflow)}_{platform}"
            mask_dir = output_dir / "masking" / dataset_dir
            mask_cmd = [
                sys.executable, str(masking_runner),
                "--workflow", workflow, "--platform", platform,
                "--model-dir", str(model_dir), "--output-dir", str(mask_dir),
                "--device", args.device, "--seed", str(args.seed),
                "--max-cluster-size", str(args.max_cluster_size),
                "--n-sample-scale", str(args.sample_scale),
            ]
            neighborhood_dir = output_dir / "neighborhood" / dataset_dir
            neighborhood_cmd = [
                sys.executable, str(neighborhood_runner),
                "--workflow", workflow, "--platform", platform,
                "--model-dir", str(model_dir), "--output-dir", str(neighborhood_dir),
                "--device", args.device, "--seed", str(args.seed),
                "--n-sample-scale", str(args.sample_scale),
                "--sizes", *(str(size) for size in args.neighborhood_sizes),
            ]
            if args.normalize_input:
                mask_cmd.append("--normalize-input")
                neighborhood_cmd.append("--normalize-input")
            if args.hash_inputs:
                mask_cmd.append("--hash-inputs")
                neighborhood_cmd.append("--hash-inputs")
            if args.hash_outputs:
                mask_cmd.append("--hash-outputs")
                neighborhood_cmd.append("--hash-outputs")

            records["commands"].append({"workflow": workflow, "platform": platform, "stage": "masking", "argv": mask_cmd})
            write_json(metadata_path, records)
            print(f"\n#### Figure 8A {workflow} / {platform} ####", flush=True)
            run(mask_cmd, ROOT)

            records["commands"].append({"workflow": workflow, "platform": platform, "stage": "neighborhood", "argv": neighborhood_cmd})
            write_json(metadata_path, records)
            print(f"\n#### Figure 8B {workflow} / {platform} ####", flush=True)
            run(neighborhood_cmd, ROOT)
            records["completed_datasets"].append(
                {
                    "workflow": workflow,
                    "platform": PLATFORM_LABELS[platform],
                    "model_artifact_dir": display_path(model_dir),
                    "masking_output_dir": display_path(mask_dir),
                    "neighborhood_output_dir": display_path(neighborhood_dir),
                }
            )
            write_json(metadata_path, records)

        plot_commands = [
            [sys.executable, str(mask_plotter), "--input_dir", str(output_dir / "masking"), "--output_dir", str(output_dir / "plots" / "masking")],
            [sys.executable, str(neighborhood_plotter), "--input_dir", str(output_dir / "neighborhood"), "--output_dir", str(output_dir / "plots" / "neighborhood")],
        ]
        for command in plot_commands:
            records["commands"].append({"stage": "plot", "argv": command})
            write_json(metadata_path, records)
            run(command, ROOT)
        assembly_command = [
            sys.executable, str(assembler),
            "--masking-plot", str(output_dir / "plots" / "masking" / "masking_metrics_lineplot.png"),
            "--neighborhood-plot", str(output_dir / "plots" / "neighborhood" / "neighborhood_sensitivity_lineplot.png"),
            "--output-stem", str(output_dir / "figure8_composite"),
        ]
        records["commands"].append({"stage": "assemble", "argv": assembly_command})
        write_json(metadata_path, records)
        run(assembly_command, ROOT)
        output_roots = [output_dir / "masking", output_dir / "neighborhood", output_dir / "plots"]
        records["result_outputs"] = [
            file_record(path, args.hash_outputs)
            for base in output_roots
            for path in sorted(base.rglob("*"))
            if path.is_file()
        ]
        records["result_outputs"].extend(
            file_record(path, args.hash_outputs)
            for path in (output_dir / "figure8_composite.png", output_dir / "figure8_composite.pdf")
        )
        records["result_hashes_calculated"] = args.hash_outputs
    except Exception as error:
        records["status"] = "failed"
        records["error"] = f"{type(error).__name__}: {error}"
        records["finished_utc"] = utc_now()
        write_json(metadata_path, records)
        raise

    records["status"] = "complete"
    records["finished_utc"] = utc_now()
    write_json(metadata_path, records)
    print(f"\nComplete Figure 8 output and provenance: {output_dir}")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    execute(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
