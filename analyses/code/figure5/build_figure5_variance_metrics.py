#!/usr/bin/env python3
"""Recompute Figure 5 gene-correlation/MC-variance summaries from recorded runs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

try:
    from . import hexbin_variance_vs_perf as plotter
except ImportError:  # direct execution: python code/figure5/build_figure5_variance_metrics.py
    import hexbin_variance_vs_perf as plotter


ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS_DIR = ROOT / "workflows"
WORKFLOW_NAMES = sorted(path.stem for path in WORKFLOWS_DIR.glob("*.json"))
PLATFORM_LABELS = {"xenium": "Xenium", "visium": "Visium HD"}
TISSUE_LABELS = {
    "brain_normal": "Brain Normal",
    "breast_cancer": "Breast Cancer",
    "colon_cancer": "Colon Cancer",
    "lung_normal": "Lung Normal",
    "ovarian_cancer": "Ovarian Cancer",
    "prostate_normal": "Prostate Normal",
    "skin_cancer": "Skin Cancer",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-root", type=Path, help="Root containing run_transgcn.py run folders.")
    source.add_argument("--manifest", type=Path, help="CSV listing frozen truth, prediction, and variance inputs.")
    parser.add_argument("--root-dir", type=Path, default=ROOT, help="Base directory for relative manifest paths.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workflows", nargs="+", choices=WORKFLOW_NAMES, default=WORKFLOW_NAMES)
    parser.add_argument("--platforms", nargs="+", choices=("xenium", "visium"), default=["xenium", "visium"])
    parser.add_argument("--hash-inputs", action="store_true")
    return parser.parse_args(argv)


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def file_record(path: Path, hash_file: bool) -> dict[str, Any]:
    resolved = path.resolve()
    record: dict[str, Any] = {"path": portable_path(resolved), "size_bytes": resolved.stat().st_size}
    if hash_file:
        digest = hashlib.sha256()
        with resolved.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        record["sha256"] = digest.hexdigest()
    return record


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_run_records(run_root: Path, workflows: list[str], platforms: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    candidates: dict[tuple[str, str], list[tuple[Path, dict[str, Any]]]] = {}
    for metadata_path in sorted(run_root.rglob("run_metadata.json")):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        workflow, platform_name = metadata.get("workflow"), metadata.get("platform")
        key = (workflow, platform_name)
        if workflow not in workflows or platform_name not in platforms:
            continue
        if metadata.get("mode") != "LSGO" or metadata.get("output_variance") is not True:
            continue
        candidates.setdefault(key, []).append((metadata_path, metadata))

    records: dict[tuple[str, str], dict[str, Any]] = {}
    for workflow in workflows:
        for platform_name in platforms:
            key = (workflow, platform_name)
            found = candidates.get(key, [])
            if len(found) != 1:
                raise ValueError(
                    f"Expected exactly one successful variance-enabled LSGO run for {key}; "
                    f"found {len(found)} under {run_root}. Supply a run root with one run per pair."
                )
            metadata_path, metadata = found[0]
            if metadata.get("return_code") != 0:
                raise RuntimeError(f"Recorded TransGCN run failed: {metadata_path}")
            if metadata.get("edge_set") != "all":
                raise ValueError(f"Figure 5 expects all six edge priors; {metadata_path} used {metadata.get('edge_set')!r}.")
            artifact = metadata.get("model_artifact_dir")
            if not artifact:
                raise FileNotFoundError(f"No model_artifact_dir recorded in {metadata_path}")
            artifact_dir = Path(artifact)
            if not artifact_dir.is_absolute():
                artifact_dir = ROOT / artifact_dir
            if not artifact_dir.is_dir():
                raise FileNotFoundError(f"Recorded model output folder is missing: {artifact_dir}")
            metadata["_metadata_path"] = metadata_path
            metadata["_artifact_dir"] = artifact_dir.resolve()
            records[key] = metadata
    return records


def read_manifest_records(
    manifest_path: Path,
    root_dir: Path,
    workflows: list[str],
    platforms: list[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Read explicit manuscript-era prediction/variance CSV pairs."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Figure 5 input manifest not found: {manifest_path}")
    frame = pd.read_csv(manifest_path, dtype=str).fillna("")
    required = {"workflow", "platform", "truth_csv", "pred_csv", "variance_csv"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Figure 5 manifest is missing columns: {sorted(missing)}")
    frame["workflow"] = frame["workflow"].str.strip()
    frame["platform"] = frame["platform"].str.strip().str.lower()
    for column in ("workflow", "platform", "truth_csv", "pred_csv", "variance_csv"):
        if (frame[column].str.strip() == "").any():
            raise ValueError(f"Figure 5 manifest column {column!r} contains blank values")
    invalid = set(frame["platform"]).difference({"xenium", "visium"})
    if invalid:
        raise ValueError(f"Unsupported Figure 5 platform value(s): {sorted(invalid)}")
    unknown_workflows = set(frame["workflow"]).difference(WORKFLOW_NAMES)
    if unknown_workflows:
        raise ValueError(f"Unknown Figure 5 workflow(s): {sorted(unknown_workflows)}")
    frame = frame[frame["workflow"].isin(workflows) & frame["platform"].isin(platforms)]
    if frame.empty:
        raise ValueError("No Figure 5 manifest rows remain after applying workflow/platform filters")
    if frame.duplicated(["workflow", "platform"]).any():
        raise ValueError("Figure 5 manifest has duplicate workflow/platform rows")

    root = root_dir.expanduser().resolve()
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for _, row in frame.iterrows():
        paths: dict[str, Path] = {}
        for column, key in (("truth_csv", "_truth_path"), ("pred_csv", "_prediction_path"), ("variance_csv", "_variance_path")):
            raw_path = Path(row[column]).expanduser()
            path = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Figure 5 manifest {column} is missing: {path}")
            paths[key] = path
        metadata = {
            **paths,
            "_manifest_path": manifest_path.resolve(),
            "_s1_row": row.get("s1_row", ""),
        }
        records[(row["workflow"], row["platform"])] = metadata

    expected = {(workflow, platform) for workflow in workflows for platform in platforms}
    absent = expected.difference(records)
    if absent:
        raise ValueError(f"Figure 5 manifest is missing requested workflow/platform rows: {sorted(absent)}")
    return records


def unique_csv(folder: Path, prefix: str, label: str) -> Path:
    matches = sorted(folder.glob(f"{prefix}*.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {label} CSV with prefix {prefix!r} in {folder}; found {len(matches)}.")
    return matches[0]


def safe_gene_corr(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    correlations = np.full(predicted.shape[1], np.nan, dtype=np.float64)
    for column in range(predicted.shape[1]):
        valid = np.isfinite(predicted[:, column]) & np.isfinite(truth[:, column])
        x, y = predicted[valid, column], truth[valid, column]
        if x.size >= 2 and np.std(x) > 0 and np.std(y) > 0:
            correlations[column] = float(np.corrcoef(x, y)[0, 1])
    return correlations


def compute_gene_summary(
    truth_path: Path, prediction_path: Path, variance_path: Path, tissue: str
) -> tuple[pd.DataFrame, tuple[float, float], dict[str, int]]:
    truth_frame = pd.read_csv(truth_path, index_col=0)
    prediction_frame = pd.read_csv(prediction_path, index_col=0)
    variance_frame = pd.read_csv(variance_path, index_col=0)
    for frame in (truth_frame, prediction_frame, variance_frame):
        frame.index = frame.index.astype(str)
        frame.columns = frame.columns.astype(str)
        if not frame.index.is_unique or not frame.columns.is_unique:
            raise ValueError(f"Duplicate cell or gene IDs in Figure 5 input: {frame.shape}")

    cells = truth_frame.index.intersection(prediction_frame.index, sort=False)
    cells = cells.intersection(variance_frame.index, sort=False)
    genes = truth_frame.columns.intersection(prediction_frame.columns, sort=False)
    genes = genes.intersection(variance_frame.columns, sort=False)
    if not len(cells) or not len(genes):
        raise ValueError(f"No shared cell/gene entries across Figure 5 inputs under {truth_path.parent}.")

    truth = truth_frame.loc[cells, genes].to_numpy(dtype=np.float64)
    prediction = prediction_frame.loc[cells, genes].to_numpy(dtype=np.float64)
    variance = variance_frame.loc[cells, genes].to_numpy(dtype=np.float64)
    correlations = safe_gene_corr(prediction, truth)
    finite_variance = np.isfinite(variance)
    counts = finite_variance.sum(axis=0)
    mean_variance = np.full(len(genes), np.nan, dtype=np.float64)
    valid_count = counts > 0
    mean_variance[valid_count] = np.where(finite_variance, variance, 0.0).sum(axis=0)[valid_count] / counts[valid_count]
    finite_means = np.isfinite(mean_variance)
    normalized_variance = np.full(len(genes), np.nan, dtype=np.float64)
    if finite_means.any():
        lower, upper = np.min(mean_variance[finite_means]), np.max(mean_variance[finite_means])
        if upper - lower > 1e-12:
            normalized_variance[finite_means] = (mean_variance[finite_means] - lower) / (upper - lower)

    result = pd.DataFrame(
        {
            "tissue": tissue,
            "gene": genes,
            "gene_corr": correlations,
            "avg_gene_confidence": normalized_variance,
        }
    )
    result = result.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["gene_corr", "avg_gene_confidence"]
    )
    if len(result) >= 2 and result["gene_corr"].nunique() > 1 and result["avg_gene_confidence"].nunique() > 1:
        r_value, p_value = pearsonr(result["gene_corr"], result["avg_gene_confidence"])
        panel_stats = (float(r_value), float(p_value))
    else:
        panel_stats = (float("nan"), float("nan"))
    counts_summary = {"common_cells": int(len(cells)), "common_genes": int(len(genes)), "genes_scored": int(len(result))}
    return result, panel_stats, counts_summary


def aggregate(
    records: dict[tuple[str, str], dict[str, Any]],
    workflows: list[str],
    platforms: list[str],
    output_dir: Path,
    hash_inputs: bool,
    input_index: str | None = None,
) -> dict[str, Any]:
    started_utc = now_utc()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_manifest = []
    platform_outputs = {}
    for platform_name in platforms:
        rows = []
        panel_map = {}
        for workflow in workflows:
            metadata = records[(workflow, platform_name)]
            artifact_dir: Path | None = metadata.get("_artifact_dir")
            if artifact_dir is not None:
                truth_path = unique_csv(artifact_dir, "X_true_masked_transgcn", "ground truth")
                prediction_path = unique_csv(artifact_dir, "X_pred_masked_transgcn", "prediction")
                variance_path = unique_csv(artifact_dir, "X_pred_variance_masked_transgcn", "MC variance")
            else:
                truth_path = metadata["_truth_path"]
                prediction_path = metadata["_prediction_path"]
                variance_path = metadata["_variance_path"]
            tissue = TISSUE_LABELS.get(workflow, workflow.replace("_", " ").title())
            frame, stats, counts = compute_gene_summary(truth_path, prediction_path, variance_path, tissue)
            rows.append(frame)
            panel_map[tissue] = stats
            run_manifest.append(
                {
                    "workflow": workflow,
                    "tissue": tissue,
                    "platform": PLATFORM_LABELS[platform_name],
                    "input_source": "fresh TransGCN run" if artifact_dir is not None else "frozen manuscript-era prediction outputs",
                    "training_run_metadata": file_record(metadata["_metadata_path"], hash_inputs) if metadata.get("_metadata_path") else None,
                    "model_artifact_dir": portable_path(artifact_dir) if artifact_dir is not None else None,
                    "s1_row": metadata.get("_s1_row", ""),
                    "inputs": {
                        "truth": file_record(truth_path, hash_inputs),
                        "prediction": file_record(prediction_path, hash_inputs),
                        "variance": file_record(variance_path, hash_inputs),
                    },
                    **counts,
                    "gene_level_metric": "Pearson correlation over all paired cells; mean predicted MC-dropout variance per gene, min-max normalized within tissue.",
                }
            )

        tissue_rows = pd.concat(rows, ignore_index=True)
        all_rows = tissue_rows.copy()
        all_rows["tissue"] = "All tissues"
        combined = pd.concat((tissue_rows, all_rows), ignore_index=True)
        all_valid = all_rows.dropna(subset=["gene_corr", "avg_gene_confidence"])
        if len(all_valid) >= 2 and all_valid["gene_corr"].nunique() > 1 and all_valid["avg_gene_confidence"].nunique() > 1:
            r_value, p_value = pearsonr(all_valid["gene_corr"], all_valid["avg_gene_confidence"])
            panel_map["All tissues"] = (float(r_value), float(p_value))
        else:
            panel_map["All tissues"] = (float("nan"), float("nan"))

        slug = "xe" if platform_name == "xenium" else "vi"
        csv_path = output_dir / f"gene_corr_variance_by_tissue_{slug}.csv"
        png_path = output_dir / f"confidence_performance_{slug}.png"
        combined.to_csv(csv_path, index=False)
        plotter.make_faceted_hexbin(combined, panel_map, png_path, PLATFORM_LABELS[platform_name], gridsize=20)
        platform_outputs[platform_name] = {
            "summary": file_record(csv_path, False),
            "plot": file_record(png_path, False),
        }

    metadata_path = output_dir / "figure5_variance_run_metadata.json"
    output_record = {
        "analysis": "Figure 5 per-gene prediction correlation versus Monte Carlo predictive variance",
        "status": "complete",
        "started_utc": started_utc,
        "finished_utc": now_utc(),
        "runtime": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__},
        "workflows": workflows,
        "platforms": {key: PLATFORM_LABELS[key] for key in platforms},
        "input_index": input_index,
        "variance_definition": "Mean per-cell MC-dropout predictive variance for each gene, followed by min-max normalization across genes within tissue; uses the original Figure 5 transformation.",
        "correlation_definition": "Per-gene Pearson correlation over all cells shared by the truth, prediction, and variance CSVs (not the Figure 3 best-75%-cell metric).",
        "inputs": run_manifest,
        "outputs": platform_outputs,
        "input_hashes_calculated": hash_inputs,
    }
    write_json(metadata_path, output_record)
    return output_record


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    if args.run_root:
        run_root = args.run_root.expanduser().resolve()
        if not run_root.is_dir():
            raise FileNotFoundError(f"Run root not found: {run_root}")
        records = read_run_records(run_root, list(args.workflows), list(args.platforms))
        input_index = str(run_root)
    else:
        manifest_path = args.manifest.expanduser().resolve()
        records = read_manifest_records(
            manifest_path,
            args.root_dir,
            list(args.workflows),
            list(args.platforms),
        )
        input_index = str(manifest_path)
    aggregate(
        records,
        list(args.workflows),
        list(args.platforms),
        output_dir,
        args.hash_inputs,
        input_index=input_index,
    )
    print(f"Rebuilt Figure 5 metrics and platform plots under {output_dir}")
    print(f"Run record: {output_dir / 'figure5_variance_run_metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
