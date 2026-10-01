#!/usr/bin/env python3
"""Run a small TransGCN experiment using only HPCA covariance edges.

This is intentionally a thin orchestration layer around the pipeline scripts in
``core``.  It does not alter the copied training code; it fixes the edge input
to exactly one pair:

    edges/human_logcounts.csv_cov.npy.gz
    edges/human_logcounts.csv_genes.txt
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CORE = PACKAGE_ROOT / "core"
EDGES = PACKAGE_ROOT / "edges"


def command_text(command: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def run_step(label: str, command: list[str], dry_run: bool) -> None:
    print(f"\n[{label}]\n{command_text(command)}", flush=True)
    if not dry_run:
        subprocess.run(command, cwd=CORE, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/test TransGCN with only the HPCA human-logcounts covariance graph."
    )
    parser.add_argument("--xenium-h5ad", required=True, help="Prepared spatial/Xenium h5ad input.")
    parser.add_argument("--scrna-h5ad", required=True, help="Prepared scRNA-seq h5ad input.")
    parser.add_argument("--out-dir", required=True, help="Directory for this experiment's outputs.")
    parser.add_argument("--run-name", default="hpca_covariance", help="Name of the output run directory.")
    parser.add_argument("--mode", choices=["LSGO", "X2X"], default="X2X")
    parser.add_argument("--device", default="cuda", help="Torch device, for example cuda or cpu.")
    parser.add_argument("--epochs", type=int, default=2, help="Training epochs; 2 is a quick smoke experiment.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sample-scale", type=int, default=1)
    parser.add_argument("--mask-frac", type=float, default=0.16)
    parser.add_argument("--gcn-chunk-size", type=int, default=-1)
    parser.add_argument("--gcn-dim", type=int, default=8)
    parser.add_argument("--max-edges", type=int, default=-1)
    parser.add_argument("--edge-sample-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-sample", type=int, default=-1)
    parser.add_argument("--key-sc", default=None)
    parser.add_argument("--key-xe", default=None)
    parser.add_argument("--pre-normalized-sc", action="store_true")
    parser.add_argument("--pre-normalized-xe", action="store_true")
    parser.add_argument("--sim-spot", action="store_true")
    parser.add_argument("--output-variance", action="store_true")
    parser.add_argument("--skip-test", action="store_true", help="Stop after training.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    xenium = Path(args.xenium_h5ad).expanduser().resolve()
    scrna = Path(args.scrna_h5ad).expanduser().resolve()
    output_root = Path(args.out_dir).expanduser().resolve()
    run_dir = output_root / args.run_name

    if not args.dry_run:
        if not xenium.is_file():
            raise FileNotFoundError(f"Missing spatial input: {xenium}")
        if not scrna.is_file():
            raise FileNotFoundError(f"Missing scRNA input: {scrna}")
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)

    predictor = run_dir / f"{scrna.stem}.predictor.h5ad"
    predicted = run_dir / f"{scrna.stem}.predicted.h5ad"
    samples = run_dir / "train_knn_samples"
    edge_index = run_dir / "gene_edge_index.pt"
    model = run_dir / "spatial_set_transformer.pt"
    hpca_covariance = EDGES / "human_logcounts.csv_cov.npy.gz"
    hpca_genes = EDGES / "human_logcounts.csv_genes.txt"

    common_sample_args = [
        "--xenium_h5ad", str(xenium),
        "--scrna_h5ad", str(scrna),
        "--mode", args.mode,
        "--masked_genes_ratio", str(args.mask_frac),
        "--output_dir", str(samples),
        "--predictor_file", str(predictor),
        "--predicted_file", str(predicted),
        "--edge_index_file", str(edge_index),
        "--n_sample_scale", str(args.sample_scale),
        "--seed", str(args.seed),
        "--edge_cov_gene_list", str(hpca_covariance), str(hpca_genes),
    ]
    if args.pre_normalized_sc:
        common_sample_args.append("--pre_normalized_sc")
    if args.key_sc:
        common_sample_args += ["--key_sc", args.key_sc]
    if args.key_xe:
        common_sample_args += ["--key_xe", args.key_xe]
    if args.sim_spot:
        common_sample_args.append("--sim_spot")

    run_step(
        "generate HPCA-covariance samples",
        [sys.executable, str(CORE / "generate_samples_multi_edges.py"), *common_sample_args],
        args.dry_run,
    )

    train_args = [
        "--model_path", str(model),
        "--predictor_file", str(predictor),
        "--predicted_file", str(predicted),
        "--device", args.device,
        "--sample_folder", str(samples),
        "--edge_file", str(edge_index),
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--gcn_chunk_size", str(args.gcn_chunk_size),
        "--gcn_dim", str(args.gcn_dim),
        "--max_edges", str(args.max_edges),
        "--edge_sample_seed", str(args.edge_sample_seed),
        "--seed", str(args.seed),
    ]
    run_step(
        "train TransGCN",
        [sys.executable, str(CORE / "spatial_set_transformer_mem_efficient.py"), *train_args],
        args.dry_run,
    )

    if not args.skip_test:
        test_args = [
            "--model_path", str(model),
            "--predictor_file", str(predictor),
            "--predicted_file", str(predicted),
            "--xenium_h5ad", str(xenium),
            "--n_sample", str(args.n_sample),
            "--edge_file", str(edge_index),
            "--out_dir", str(run_dir),
            "--device", args.device,
            "--mode", args.mode,
            "--seed", str(args.seed),
        ]
        if args.pre_normalized_xe:
            test_args.append("--pre_normalized")
        if args.key_xe:
            test_args += ["--key_xe", args.key_xe]
        if args.output_variance:
            test_args.append("--output_variance")
        run_step(
            "run TransGCN inference",
            [sys.executable, str(CORE / "test.py"), *test_args],
            args.dry_run,
        )

    if args.dry_run:
        print("\nDry run complete. The only edge pair is HPCA human-logcounts covariance.")
    else:
        print(f"\nCompleted: {run_dir}")


if __name__ == "__main__":
    main()
