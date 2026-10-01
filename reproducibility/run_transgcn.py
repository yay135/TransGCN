#!/usr/bin/env python3
"""Run a recorded TransGCN workflow from package-relative prepared inputs.

The run metadata captures the exact command, workflow configuration, software
runtime, seed, input paths/sizes, optional input checksums, and output inventory.
This wrapper launches one tissue/platform/mode combination; it does not download
missing source accessions or run the six baseline methods.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from typing import Any

from source_manifest import build_source_manifest


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = ROOT / "workflows"
EDGE_PAIRS = {
    "refinebio_cov": ("edges/HOMO_SAPIENS.tsv_cov.npy.gz", "edges/HOMO_SAPIENS.tsv_genes.txt"),
    "refinebio_cor": ("edges/HOMO_SAPIENS.tsv_cor.npy.gz", "edges/HOMO_SAPIENS.tsv_genes.txt"),
    "refinebio_inverse_rmad": ("edges/HOMO_SAPIENS.tsv_ratio_MAD_inv.npy.gz", "edges/HOMO_SAPIENS.tsv_genes.txt"),
    "hpca_cor": ("edges/human_logcounts.csv_cor.npy.gz", "edges/human_logcounts.csv_genes.txt"),
    "hpca_cov": ("edges/human_logcounts.csv_cov.npy.gz", "edges/human_logcounts.csv_genes.txt"),
    "hpca_inverse_rmad": ("edges/human_logcounts.csv_ratio_MAD_inv.npy.gz", "edges/human_logcounts.csv_genes.txt"),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path, hash_file: bool) -> dict[str, Any]:
    resolved = path.resolve()
    try:
        display_path = resolved.relative_to(ROOT).as_posix()
    except ValueError:
        display_path = str(resolved)
    item: dict[str, Any] = {
        "path": display_path,
        "size_bytes": resolved.stat().st_size,
    }
    if hash_file:
        item["sha256"] = sha256_file(resolved)
    return item


def git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def runtime_record() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_revision": git_revision(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda_runtime"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as error:  # metadata collection must not mask the real run
        info["torch_runtime_check"] = f"{type(error).__name__}: {error}"
    return info


def parse_args() -> argparse.Namespace:
    workflows = sorted(path.stem for path in WORKFLOW_DIR.glob("*.json"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True, choices=workflows)
    parser.add_argument("--platform", required=True, choices=("xenium", "visium"))
    parser.add_argument("--mode", choices=("LSGO", "X2X"), default="LSGO")
    parser.add_argument("--edge-set", choices=("all", "hpca-cov"), default="all")
    parser.add_argument("--out-dir", type=Path, help="New/empty destination; defaults to a timestamped package runs/ path.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sample-scale", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-edges", type=int, default=-1)
    parser.add_argument("--output-variance", action="store_true", help="Save MC-dropout predictive variance for the imputed genes.")
    parser.add_argument("--key-sc", default=None)
    parser.add_argument("--key-xe", default=None)
    parser.add_argument("--hash-inputs", action="store_true", help="Calculate SHA-256 for every prepared input and edge file (can take time for large h5ad files).")
    parser.add_argument("--hash-outputs", action="store_true", help="Calculate SHA-256 for every output file after the run (can take time for large outputs).")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print the exact command without creating output files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = WORKFLOW_DIR / f"{args.workflow}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    prepared = config["prepared_inputs"]
    input_paths = [
        (WORKFLOW_DIR / prepared["scrna"]).resolve(),
        (WORKFLOW_DIR / prepared[args.platform]).resolve(),
    ]
    if args.edge_set == "all":
        edge_names = list(EDGE_PAIRS)
    else:
        edge_names = ["hpca_cov"]
    edge_paths = [ROOT / relative for name in edge_names for relative in EDGE_PAIRS[name]]
    required_paths = [config_path, *input_paths, *edge_paths]
    missing = [path for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing workflow input(s):\n" + "\n".join(str(path) for path in missing))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out_dir or ROOT / "runs" / "transgcn" / f"{args.workflow}_{args.platform}_{args.mode}_{args.edge_set}_{stamp}"
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {out_dir}")

    edge_args = [str(path) for path in edge_paths]
    command = [
        sys.executable,
        str(ROOT / "core" / "benchmark_transgcn.py"),
        "--run_dir", str(out_dir),
        "--xenium_h5ad", str(input_paths[1]),
        "--scrna_h5ad", str(input_paths[0]),
        "--mode", args.mode,
        "--device", args.device,
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--sample_scale", str(args.sample_scale),
        "--seed", str(args.seed),
        "--max_edges", str(args.max_edges),
        "--pre_normalized_sc",
        "--pre_normalized_xe",
        "--flag", f"{args.workflow}_{args.platform}_{args.edge_set}",
        "--edge_cov_gene_list", *edge_args,
    ]
    if args.key_sc:
        command.extend(("--key_sc", args.key_sc))
    if args.key_xe:
        command.extend(("--key_xe", args.key_xe))
    if args.output_variance:
        command.append("--output_variance")

    if args.dry_run:
        print(json.dumps({"out_dir": str(out_dir), "command": command}, indent=2))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = [config_path, *input_paths, *edge_paths]
    metadata: dict[str, Any] = {
        "workflow": args.workflow,
        "catalogue_entries": config.get("manuscript_catalogue", []),
        "platform": args.platform,
        "mode": args.mode,
        "edge_set": args.edge_set,
        "output_variance": args.output_variance,
        "seed": args.seed,
        "command": command,
        "source_snapshot": build_source_manifest(ROOT),
        "started_utc": utc_now(),
        "runtime": runtime_record(),
        "inputs": [file_record(path, args.hash_inputs) for path in inputs],
        "input_hashes_calculated": args.hash_inputs,
        "output_hashes_calculated": args.hash_outputs,
        "return_code": None,
        "finished_utc": None,
        "model_artifact_dir": None,
        "outputs": [],
    }
    metadata_path = out_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    log_path = out_dir / "runner.log"
    print(f"Run directory: {out_dir}")
    print("Command: " + shlex.join(command))
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT / "core",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        return_code = process.wait()

    metadata["return_code"] = return_code
    metadata["finished_utc"] = utc_now()
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and path.name != metadata_path.name:
            metadata["outputs"].append(file_record(path, args.hash_outputs))
    model_paths = sorted(
        path for path in out_dir.rglob("spatial_set_transformer.pt") if path.is_file()
    )
    if len(model_paths) == 1:
        try:
            metadata["model_artifact_dir"] = model_paths[0].parent.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            metadata["model_artifact_dir"] = str(model_paths[0].parent.resolve())
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if return_code:
        print(f"TransGCN exited with status {return_code}; see {log_path}", file=sys.stderr)
    else:
        print(f"Recorded successful TransGCN run in {metadata_path}")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
