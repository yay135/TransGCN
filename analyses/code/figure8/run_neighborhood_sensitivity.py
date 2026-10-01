#!/usr/bin/env python3
"""Run manuscript-aligned fixed-weight neighborhood-size inference sensitivity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd

try:
    from .sensitivity_common import (
        ROOT, PLATFORM_LABELS, display_path, file_record, load_workflow,
        resolve_model_files, runtime_record, spatial_input, tissue_label, utc_now,
        workflow_names, write_json,
    )
except ImportError:  # direct execution: python code/figure8/run_neighborhood_sensitivity.py
    from sensitivity_common import (
        ROOT, PLATFORM_LABELS, display_path, file_record, load_workflow,
        resolve_model_files, runtime_record, spatial_input, tissue_label, utc_now,
        workflow_names, write_json,
    )


DEFAULT_SIZES = (32, 64, 128, 256)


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
        help="New/empty directory for this tissue/platform's inference outputs and metrics.",
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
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
        help="Record SHA-256 for prediction and metric outputs; this adds I/O time.",
    )
    return parser.parse_args(argv)


def prediction_pair(directory: Path) -> tuple[Path, Path]:
    true_files = sorted(directory.glob("X_true_masked_transgcn*.csv"))
    pred_files = sorted(directory.glob("X_pred_masked_transgcn*.csv"))
    true_by_pred = {path.name.replace("X_true_", "X_pred_", 1): path for path in true_files}
    for pred in reversed(pred_files):
        true = true_by_pred.get(pred.name)
        if true is not None:
            return true, pred
    raise FileNotFoundError(f"No paired LSGO truth/prediction CSV files in {directory}.")


def csv_ids(path: Path) -> pd.Index:
    frame = pd.read_csv(path, usecols=[0])
    return pd.Index(frame.iloc[:, 0].astype(str))


def csv_genes(path: Path) -> pd.Index:
    return pd.Index(pd.read_csv(path, nrows=0).columns[1:].astype(str))


def aligned_pair(
    true_path: Path, pred_path: Path, cells: pd.Index, genes: pd.Index
) -> tuple[np.ndarray, np.ndarray]:
    true_frame = pd.read_csv(true_path, index_col=0)
    pred_frame = pd.read_csv(pred_path, index_col=0)
    true_frame.index = true_frame.index.astype(str)
    pred_frame.index = pred_frame.index.astype(str)
    true_frame.columns = true_frame.columns.astype(str)
    pred_frame.columns = pred_frame.columns.astype(str)
    if not true_frame.index.is_unique or not pred_frame.index.is_unique:
        raise ValueError(f"Duplicate cell IDs in prediction pair under {true_path.parent}.")
    if not true_frame.columns.is_unique or not pred_frame.columns.is_unique:
        raise ValueError(f"Duplicate gene IDs in prediction pair under {true_path.parent}.")
    return (
        true_frame.loc[cells, genes].to_numpy(dtype=np.float64),
        pred_frame.loc[cells, genes].to_numpy(dtype=np.float64),
    )


def pairwise_gene_correlations(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Pairwise-complete Pearson matrix: rows are true genes, columns predicted genes."""
    true_valid = np.isfinite(true)
    pred_valid = np.isfinite(pred)
    x = np.where(true_valid, true, 0.0)
    y = np.where(pred_valid, pred, 0.0)
    x_valid = true_valid.astype(np.float64)
    y_valid = pred_valid.astype(np.float64)
    count = x_valid.T @ y_valid
    safe_count = np.maximum(count, 1.0)
    sum_x = x.T @ y_valid
    sum_y = x_valid.T @ y
    sum_xy = x.T @ y
    sum_x2 = np.square(x).T @ y_valid
    sum_y2 = x_valid.T @ np.square(y)
    covariance = sum_xy - sum_x * sum_y / safe_count
    variance_x = np.maximum(sum_x2 - np.square(sum_x) / safe_count, 0.0)
    variance_y = np.maximum(sum_y2 - np.square(sum_y) / safe_count, 0.0)
    denominator = np.sqrt(variance_x * variance_y)
    correlations = np.full_like(covariance, np.nan)
    np.divide(
        covariance,
        denominator,
        out=correlations,
        where=(count >= 2) & (denominator > 1e-12),
    )
    return np.clip(correlations, -1.0, 1.0)


def score_pair(
    true: np.ndarray, pred: np.ndarray, genes: list[str]
) -> tuple[dict[str, float | int], pd.DataFrame]:
    correlations = np.full(true.shape[1], np.nan)
    normalized_rmse = np.full(true.shape[1], np.nan)
    for column in range(true.shape[1]):
        valid = np.isfinite(true[:, column]) & np.isfinite(pred[:, column])
        x, y = true[valid, column], pred[valid, column]
        if not x.size:
            continue
        rmse = float(np.sqrt(np.mean(np.square(y - x))))
        true_sd = float(np.std(x))
        if true_sd > 1e-12:
            normalized_rmse[column] = rmse / true_sd
        if x.size >= 2:
            keep = max(1, int(x.size * 0.75))
            selected = np.argsort(np.square(x - y), kind="stable")[:keep]
            x_best, y_best = x[selected], y[selected]
            if np.std(x_best) > 1e-12 and np.std(y_best) > 1e-12:
                correlations[column] = float(np.corrcoef(x_best, y_best)[0, 1])

    matrix = pairwise_gene_correlations(true, pred)
    n_genes = matrix.shape[0]
    correct = np.diag(matrix).copy()
    null = matrix[~np.eye(n_genes, dtype=bool)]
    null = null[np.isfinite(null)]
    recall = np.full(n_genes, np.nan)
    valid_correct = np.isfinite(correct)
    if null.size:
        recall[valid_correct] = (null[None, :] < correct[valid_correct, None]).mean(axis=1)

    per_gene = pd.DataFrame(
        {
            "gene": genes,
            "pearson_r_top75pct": correlations,
            "rmse_over_true_sd": normalized_rmse,
            "rank_recall": recall,
        }
    )
    summary = {
        "n_cells_common": int(true.shape[0]),
        "n_genes_scored": int(true.shape[1]),
        "per_gene_correlation": float(np.nanmean(correlations)),
        "normalized_rmse": float(np.nanmedian(normalized_rmse)),
        "per_gene_recall": float(np.nanmean(recall)),
    }
    return summary, per_gene


def execute(args: argparse.Namespace) -> Path:
    sizes = list(dict.fromkeys(args.sizes))
    if len(sizes) < 2 or any(size < 8 for size in sizes):
        raise ValueError("Provide at least two distinct neighborhood sizes, each >= 8 cells.")
    if args.n_sample_scale < 1:
        raise ValueError("--n-sample-scale must be positive.")

    config, config_path = load_workflow(args.workflow)
    spatial_path = spatial_input(args.workflow, args.platform)
    model_dir, model_files = resolve_model_files(args.model_dir)
    test_script = ROOT / "core" / "test.py"
    if not test_script.is_file():
        raise FileNotFoundError(f"TransGCN inference script is missing: {test_script}")
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    input_records = {"workflow_config": config_path, "spatial": spatial_path, **model_files}
    metadata: dict[str, Any] = {
        "analysis": "Figure 8B fixed-weight neighborhood-size sensitivity",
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
        "neighborhood_sizes": sizes,
        "n_sample_scale": args.n_sample_scale,
        "pre_normalized_input": not args.normalize_input,
        "analysis_scope": "Inference-time neighborhood sensitivity with fixed pretrained weights; no retraining.",
        "metrics": {
            "per_gene_correlation": "Mean per-gene Pearson r after retaining the lowest-error 75% of common cells.",
            "normalized_rmse": "Median per-gene RMSE divided by that gene's ground-truth population standard deviation.",
            "per_gene_recall": "Mean rank-based recall: fraction of finite off-diagonal gene correlations below each matched-gene correlation.",
            "paired_comparison": "Truth/prediction matrices are restricted to cells and target genes common to every requested neighborhood size.",
        },
        "inputs": {
            label: file_record(path, args.hash_inputs)
            for label, path in input_records.items()
        },
        "commands": [],
        "sizes_completed": [],
        "input_hashes_calculated": args.hash_inputs,
        "output_hashes_calculated": args.hash_outputs,
    }
    metadata_path = output_dir / "neighborhood_run_metadata.json"
    write_json(metadata_path, metadata)

    try:
        run_pairs: dict[int, tuple[Path, Path]] = {}
        for size in sizes:
            run_dir = output_dir / f"neighbors_{size:03d}"
            run_dir.mkdir()
            command = [
                sys.executable,
                str(test_script),
                "--model_path", str(model_files["model"]),
                "--predictor_file", str(model_files["predictor"]),
                "--predicted_file", str(model_files["predicted"]),
                "--xenium_h5ad", str(spatial_path),
                "--edge_file", str(model_files["edge"]),
                "--out_dir", str(run_dir),
                "--device", args.device,
                "--mode", "LSGO",
                "--max_cluster_size", str(size),
                "--n_sample_scale", str(args.n_sample_scale),
                "--seed", str(args.seed),
            ]
            if not args.normalize_input:
                command.append("--pre_normalized")
            if args.key_xe:
                command.extend(("--key_xe", args.key_xe))
            metadata["commands"].append({"neighborhood_size": size, "command": command})
            write_json(metadata_path, metadata)
            print(f"\n=== Figure 8B: {args.workflow} / {args.platform}, neighborhood {size} ===", flush=True)
            subprocess.run(command, cwd=ROOT / "core", check=True)
            true_path, pred_path = prediction_pair(run_dir)
            metadata["commands"][-1]["ground_truth"] = file_record(true_path, args.hash_outputs)
            metadata["commands"][-1]["prediction"] = file_record(pred_path, args.hash_outputs)
            run_pairs[size] = (true_path, pred_path)
            metadata["sizes_completed"].append(size)
            write_json(metadata_path, metadata)

        cell_sets = [
            csv_ids(true_path).intersection(csv_ids(pred_path), sort=False)
            for true_path, pred_path in run_pairs.values()
        ]
        common_cells = cell_sets[0]
        for cells in cell_sets[1:]:
            common_cells = common_cells.intersection(cells, sort=False)
        if not len(common_cells):
            raise ValueError("No shared evaluation cells across neighborhood sizes.")

        gene_sets = [
            csv_genes(true_path).intersection(csv_genes(pred_path), sort=False)
            for true_path, pred_path in run_pairs.values()
        ]
        common_genes = gene_sets[0]
        for genes in gene_sets[1:]:
            common_genes = common_genes.intersection(genes, sort=False)
        if len(common_genes) < 2:
            raise ValueError("Fewer than two shared target genes; rank recall is undefined.")

        summary_rows = []
        per_gene_tables = []
        for size, (true_path, pred_path) in run_pairs.items():
            true, pred = aligned_pair(true_path, pred_path, common_cells, common_genes)
            metrics, per_gene = score_pair(true, pred, common_genes.astype(str).tolist())
            per_gene.insert(0, "neighborhood_size", size)
            per_gene.insert(0, "platform", PLATFORM_LABELS[args.platform])
            per_gene.insert(0, "tissue", tissue_label(args.workflow))
            per_gene_tables.append(per_gene)
            summary_rows.append(
                {
                    "tissue": tissue_label(args.workflow),
                    "platform": PLATFORM_LABELS[args.platform],
                    "neighborhood_size": size,
                    **metrics,
                    "ground_truth_file": display_path(true_path),
                    "prediction_file": display_path(pred_path),
                }
            )

        summary = pd.DataFrame(summary_rows).sort_values("neighborhood_size")
        summary.to_csv(output_dir / "neighborhood_summary.csv", index=False)
        per_gene_path = output_dir / "neighborhood_per_gene_metrics.csv"
        pd.concat(per_gene_tables, ignore_index=True).to_csv(per_gene_path, index=False)
        metadata["derived_outputs"] = [
            file_record(output_dir / "neighborhood_summary.csv", args.hash_outputs),
            file_record(per_gene_path, args.hash_outputs),
        ]
        metadata["common_evaluation_cells"] = int(len(common_cells))
        metadata["common_target_genes"] = int(len(common_genes))
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(error).__name__}: {error}"
        metadata["finished_utc"] = utc_now()
        write_json(metadata_path, metadata)
        raise

    metadata["status"] = "complete"
    metadata["finished_utc"] = utc_now()
    write_json(metadata_path, metadata)
    print(f"\nSaved Figure 8B neighborhood outputs: {output_dir}")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    execute(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
