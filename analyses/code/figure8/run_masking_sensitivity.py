#!/usr/bin/env python3
"""Run manuscript-aligned, inference-only predictor-gene masking sensitivity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import anndata as ad
import numpy as np
from scipy import sparse

try:
    from .sensitivity_common import (
        ROOT, PLATFORM_LABELS, display_path, file_record, load_workflow,
        resolve_model_files, runtime_record, spatial_input, tissue_label, utc_now,
        workflow_names, write_json,
    )
except ImportError:  # direct execution: python code/figure8/run_masking_sensitivity.py
    from sensitivity_common import (
        ROOT, PLATFORM_LABELS, display_path, file_record, load_workflow,
        resolve_model_files, runtime_record, spatial_input, tissue_label, utc_now,
        workflow_names, write_json,
    )


DEFAULT_LEVELS = (0.10, 0.20, 0.30, 0.50)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True, choices=workflow_names())
    parser.add_argument("--platform", required=True, choices=("xenium", "visium"))
    parser.add_argument(
        "--model-dir",
        required=True,
        type=Path,
        help="TransGCN benchmark artifact folder or run_transgcn.py run folder.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="New/empty directory for this tissue/platform's masked inputs and predictions.",
    )
    parser.add_argument("--levels", nargs="+", type=float, default=DEFAULT_LEVELS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-cluster-size", type=int, default=128)
    parser.add_argument("--n-sample-scale", type=int, default=3)
    parser.add_argument(
        "--normalize-input",
        action="store_true",
        help="Normalize/log1p spatial input in test.py; default assumes prepared log-normalized inputs.",
    )
    parser.add_argument("--key-xe", default=None)
    parser.add_argument(
        "--hash-inputs",
        action="store_true",
        help="Record SHA-256 for model/input files; hashing large h5ad files adds I/O time.",
    )
    parser.add_argument(
        "--hash-outputs",
        action="store_true",
        help="Record SHA-256 for masked h5ad and prediction outputs; this adds I/O time.",
    )
    return parser.parse_args(argv)


def validate_levels(levels: list[float]) -> list[tuple[float, int]]:
    if not levels or any(not 0.0 < level < 1.0 for level in levels):
        raise ValueError("--levels must contain fractions strictly between 0 and 1.")
    percentages = [int(round(level * 100)) for level in levels]
    if any(abs(level * 100 - pct) > 1e-8 for level, pct in zip(levels, percentages)):
        raise ValueError("Masking levels must be whole percentages for the figure-8 output layout.")
    if percentages != sorted(set(percentages)):
        raise ValueError("Masking levels must be distinct and in ascending order.")
    return list(zip(levels, percentages))


def find_prediction_pair(output_dir: Path) -> tuple[Path, Path]:
    true_files = sorted(output_dir.glob("X_true_masked_transgcn*.csv"))
    pred_files = sorted(output_dir.glob("X_pred_masked_transgcn*.csv"))
    true_by_pred = {path.name.replace("X_true_", "X_pred_", 1): path for path in true_files}
    for pred_path in reversed(pred_files):
        true_path = true_by_pred.get(pred_path.name)
        if true_path is not None:
            return true_path, pred_path
    raise FileNotFoundError(f"No paired LSGO truth/prediction CSV files in {output_dir}.")


def prepare_masked_input(
    spatial: ad.AnnData,
    predictor_names: list[str],
    level: float,
    permutation: np.ndarray,
    output_path: Path,
) -> list[str]:
    spatial_names = [str(name).lower() for name in spatial.var_names]
    if len(set(spatial_names)) != len(spatial_names):
        raise ValueError("Spatial input has duplicate gene names after lower-case normalization.")
    if len(set(predictor_names)) != len(predictor_names):
        raise ValueError("Model predictor file has duplicate gene names after lower-case normalization.")
    spatial_index = {name: index for index, name in enumerate(spatial_names)}
    eligible = [name for name in predictor_names if name in spatial_index]
    if not eligible:
        raise ValueError("No pretrained predictor genes are present in the spatial input.")
    if len(permutation) != len(eligible):
        raise ValueError("Masking permutation does not match the available predictor-gene set.")

    n_mask = max(1, int(round(level * len(eligible))))
    selected_names = [eligible[int(index)] for index in permutation[:n_mask]]
    selected_indices = [spatial_index[name] for name in selected_names]
    values = spatial.X.toarray() if sparse.issparse(spatial.X) else np.asarray(spatial.X).copy()
    values = np.asarray(values, dtype=np.float32)
    replacement_values = values[:, selected_indices].mean(axis=0)
    values[:, selected_indices] = replacement_values[None, :]

    masked = spatial.copy()
    masked.var_names = spatial.var_names.copy()
    masked.X = values
    masked.write_h5ad(output_path)
    return selected_names


def execute(args: argparse.Namespace) -> Path:
    level_pairs = validate_levels(list(args.levels))
    if args.max_cluster_size < 8 or args.n_sample_scale < 1:
        raise ValueError("--max-cluster-size must be >= 8 and --n-sample-scale must be positive.")

    config, config_path = load_workflow(args.workflow)
    spatial_path = spatial_input(args.workflow, args.platform)
    model_dir, model_files = resolve_model_files(args.model_dir)
    predictor = ad.read_h5ad(model_files["predictor"])
    predictor_names = [str(name).lower() for name in predictor.var_names]
    spatial = ad.read_h5ad(spatial_path)
    spatial_names = [str(name).lower() for name in spatial.var_names]
    eligible = [name for name in predictor_names if name in set(spatial_names)]
    if not eligible:
        raise ValueError("No pretrained predictor genes are present in the workflow spatial input.")
    permutation = np.random.default_rng(args.seed).permutation(len(eligible))

    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    test_script = ROOT / "core" / "test.py"
    if not test_script.is_file():
        raise FileNotFoundError(f"TransGCN inference script is missing: {test_script}")

    inputs = {"workflow_config": config_path, "spatial": spatial_path, **model_files}
    metadata: dict[str, Any] = {
        "analysis": "Figure 8A inference-time predictor-gene masking",
        "workflow": args.workflow,
        "manuscript_tissue": tissue_label(args.workflow),
        "manuscript_catalogue_entries": config.get("manuscript_catalogue", []),
        "platform": PLATFORM_LABELS[args.platform],
        "model_artifact_dir": display_path(model_dir),
        "started_utc": utc_now(),
        "finished_utc": None,
        "status": "running",
        "runtime": runtime_record(),
        "seed": args.seed,
        "masking_levels": [level for level, _ in level_pairs],
        "masking_definition": "Replace selected predictor-gene columns by their original spatial-input column mean; use the same seeded nested gene sets at every level; keep pretrained weights fixed.",
        "pre_normalized_input": not args.normalize_input,
        "neighborhood_size": args.max_cluster_size,
        "n_sample_scale": args.n_sample_scale,
        "inputs": {
            label: file_record(path, args.hash_inputs)
            for label, path in inputs.items()
        },
        "commands": [],
        "levels_completed": [],
        "input_hashes_calculated": args.hash_inputs,
        "output_hashes_calculated": args.hash_outputs,
    }
    metadata_path = output_dir / "run_metadata.json"
    write_json(metadata_path, metadata)

    try:
        for level, percent in level_pairs:
            level_dir = output_dir / f"mask_{percent}pct"
            level_dir.mkdir()
            masked_path = level_dir / f"masked_input_{percent}pct.h5ad"
            selected_names = prepare_masked_input(
                spatial, predictor_names, level, permutation, masked_path
            )
            genes_path = level_dir / f"masked_predictor_genes_{percent}pct.txt"
            genes_path.write_text("\n".join(selected_names) + "\n", encoding="utf-8")

            command = [
                sys.executable,
                str(test_script),
                "--model_path", str(model_files["model"]),
                "--predictor_file", str(model_files["predictor"]),
                "--predicted_file", str(model_files["predicted"]),
                "--xenium_h5ad", str(masked_path),
                "--edge_file", str(model_files["edge"]),
                "--out_dir", str(level_dir),
                "--device", args.device,
                "--mode", "LSGO",
                "--max_cluster_size", str(args.max_cluster_size),
                "--n_sample_scale", str(args.n_sample_scale),
                "--seed", str(args.seed),
            ]
            if not args.normalize_input:
                command.append("--pre_normalized")
            if args.key_xe:
                command.extend(("--key_xe", args.key_xe))
            record = {
                "masking_percent": percent,
                "masked_predictor_gene_count": len(selected_names),
                "masked_predictor_gene_list": display_path(genes_path),
                "masked_input": file_record(masked_path, args.hash_outputs),
                "command": command,
            }
            metadata["commands"].append(record)
            write_json(metadata_path, metadata)
            print(f"\n=== Figure 8A: {args.workflow} / {args.platform}, {percent}% masked ===", flush=True)
            subprocess.run(command, cwd=ROOT / "core", check=True)
            true_path, pred_path = find_prediction_pair(level_dir)
            record["ground_truth"] = file_record(true_path, args.hash_outputs)
            record["prediction"] = file_record(pred_path, args.hash_outputs)
            metadata["levels_completed"].append(percent)
            write_json(metadata_path, metadata)
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(error).__name__}: {error}"
        metadata["finished_utc"] = utc_now()
        write_json(metadata_path, metadata)
        raise

    metadata["status"] = "complete"
    metadata["finished_utc"] = utc_now()
    write_json(metadata_path, metadata)
    print(f"\nSaved Figure 8A masking outputs: {output_dir}")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    execute(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
