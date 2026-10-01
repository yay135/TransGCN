#!/usr/bin/env python3
"""Train variance-enabled TransGCN models and rebuild Figure 5A-B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_NAMES = sorted(path.stem for path in (ROOT / "workflows").glob("*.json"))
PLATFORMS = ("xenium", "visium")


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="New/empty run directory.")
    parser.add_argument("--workflows", nargs="+", choices=WORKFLOW_NAMES, default=WORKFLOW_NAMES)
    parser.add_argument("--platforms", nargs="+", choices=PLATFORMS, default=list(PLATFORMS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sample-scale", type=int, default=3)
    parser.add_argument("--max-edges", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hash-inputs", action="store_true")
    parser.add_argument("--hash-outputs", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Preflight and print all requested commands without running models.")
    return parser.parse_args(argv)


def training_command(args: argparse.Namespace, workflow: str, platform_name: str, run_dir: Path) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "reproducibility" / "run_transgcn.py"),
        "--workflow", workflow,
        "--platform", platform_name,
        "--mode", "LSGO",
        "--edge-set", "all",
        "--out-dir", str(run_dir),
        "--device", args.device,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--sample-scale", str(args.sample_scale),
        "--seed", str(args.seed),
        "--max-edges", str(args.max_edges),
        "--output-variance",
    ]
    if args.hash_inputs:
        command.append("--hash-inputs")
    if args.hash_outputs:
        command.append("--hash-outputs")
    return command


def run(command: list[str], capture: bool = False) -> subprocess.CompletedProcess[str]:
    if capture:
        return subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)
    return subprocess.run(command, cwd=ROOT, check=True, text=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.sample_scale < 1:
        raise ValueError("--epochs, --batch-size, and --sample-scale must be positive.")
    if len(set(args.workflows)) != len(args.workflows) or len(set(args.platforms)) != len(args.platforms):
        raise ValueError("Do not repeat workflow or platform names.")
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")

    plan = []
    for workflow in args.workflows:
        config_path = ROOT / "workflows" / f"{workflow}.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        for platform_name in args.platforms:
            input_paths = [ROOT / "workflows" / config["prepared_inputs"][key] for key in ("scrna", platform_name)]
            missing = [str(path) for path in input_paths if not path.is_file()]
            if missing:
                raise FileNotFoundError("Missing prepared workflow input(s):\n" + "\n".join(missing))
            run_dir = output_dir / "model_runs" / f"{workflow}_{platform_name}"
            command = training_command(args, workflow, platform_name, run_dir)
            preflight = run([*command, "--dry-run"], capture=True)
            plan.append(
                {
                    "workflow": workflow,
                    "catalogue_entries": config.get("manuscript_catalogue", []),
                    "platform": platform_name,
                    "training_run_dir": str(run_dir),
                    "training_command": command,
                    "preflight": json.loads(preflight.stdout),
                }
            )

    if args.dry_run:
        print(json.dumps({"output_dir": str(output_dir), "plan": plan}, indent=2))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, Any] = {
        "analysis": "End-to-end Figure 5A-B MC-dropout uncertainty analysis",
        "status": "running",
        "started_utc": utc_now(),
        "finished_utc": None,
        "runtime": {"python": sys.version, "platform": platform.platform()},
        "training": {
            "mode": "LSGO",
            "edge_set": "all six prior matrices",
            "output_variance": True,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "sample_scale": args.sample_scale,
            "seed": args.seed,
        },
        "plan": plan,
        "commands": [],
    }
    metadata_path = output_dir / "figure5_run_metadata.json"
    write_json(metadata_path, records)

    try:
        for item in plan:
            command = item["training_command"]
            records["commands"].append(
                {"workflow": item["workflow"], "platform": item["platform"], "stage": "train_and_predict_variance", "argv": command}
            )
            write_json(metadata_path, records)
            print(f"\n#### Figure 5 MC-dropout run: {item['workflow']} / {item['platform']} ####", flush=True)
            run(command)

        builder = ROOT / "analyses" / "code" / "figure5" / "build_figure5_variance_metrics.py"
        build_command = [
            sys.executable, str(builder),
            "--run-root", str(output_dir / "model_runs"),
            "--output-dir", str(output_dir / "figure5_analysis"),
            "--workflows", *args.workflows,
            "--platforms", *args.platforms,
        ]
        if args.hash_inputs:
            build_command.append("--hash-inputs")
        records["commands"].append({"stage": "aggregate_and_plot", "argv": build_command})
        write_json(metadata_path, records)
        run(build_command)
    except Exception as error:
        records["status"] = "failed"
        records["error"] = f"{type(error).__name__}: {error}"
        records["finished_utc"] = utc_now()
        write_json(metadata_path, records)
        raise

    records["status"] = "complete"
    records["finished_utc"] = utc_now()
    write_json(metadata_path, records)
    print(f"\nComplete Figure 5 metric tables and plots: {output_dir / 'figure5_analysis'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
