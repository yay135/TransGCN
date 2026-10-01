#!/usr/bin/env python3
"""Recompute Figure 4G per-cell correlation against spatial kNN distance.

The input run manifest is a CSV with columns ``tissue``, ``platform``,
``tool``, ``spatial_h5ad``, ``true_csv``, and ``pred_csv``. Paths may be
absolute or relative to ``--root-dir``. The checked-in legacy
``knn_distance_bench_current/bench_manifest.csv`` is an example manifest, but
its prediction files are referenced external run outputs, not bundled inputs.

For each prediction/reference pair, this script computes Pearson correlation
across shared genes per shared cell, calculates the median Euclidean distance
to the 10 nearest non-self cells from the spatial coordinates, and joins the
two tables. The metric definitions and coordinate fallback order mirror the
source builder recovered from the original workspace.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from importlib import metadata

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = PACKAGE_ROOT / "analyses" / "outputs" / "figure4g"
REQUIRED_COLUMNS = ("tissue", "platform", "tool", "spatial_h5ad", "true_csv", "pred_csv")
COORDINATE_FIELDS = (
    ("spatial", "spatial"),
    ("X_spatial", "X_spatial"),
)
OBS_COORDINATE_FIELDS = (
    ("spatial_x", "spatial_y"),
    ("x", "y"),
    ("X", "Y"),
    ("pxl_row_in_fullres", "pxl_col_in_fullres"),
    ("array_row", "array_col"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="CSV run index with one row per tissue/platform/tool.")
    parser.add_argument("--root-dir", type=Path, default=PACKAGE_ROOT, help="Base directory for relative manifest paths.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--tissue", action="append", help="Optional exact tissue filter; may be repeated.")
    parser.add_argument("--platform", action="append", help="Optional exact platform filter; may be repeated.")
    parser.add_argument("--tool", action="append", help="Optional exact tool filter; may be repeated.")
    parser.add_argument("--hash-inputs", action="store_true", help="SHA-256 hash h5ad/CSV inputs (can take time).")
    return parser.parse_args()


def resolve_input(raw_path: str, root: Path) -> Path:
    path = Path(raw_path)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def read_run_manifest(path: Path, root: Path, args: argparse.Namespace) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Run manifest not found: {path}")
    manifest = pd.read_csv(path, dtype=str).fillna("")
    missing = set(REQUIRED_COLUMNS).difference(manifest.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    for column in REQUIRED_COLUMNS:
        if (manifest[column].str.strip() == "").any():
            raise ValueError(f"Manifest column {column!r} contains blank values")

    for selector, column in ((args.tissue, "tissue"), (args.platform, "platform"), (args.tool, "tool")):
        if selector:
            manifest = manifest[manifest[column].isin(selector)]
    if manifest.empty:
        raise ValueError("No run-manifest rows remain after applying filters")
    if manifest.duplicated(["tissue", "platform", "tool"]).any():
        duplicates = manifest.loc[manifest.duplicated(["tissue", "platform", "tool"], keep=False),
                                  ["tissue", "platform", "tool"]]
        raise ValueError(f"Duplicate tissue/platform/tool entries:\n{duplicates.to_string(index=False)}")

    for column in ("spatial_h5ad", "true_csv", "pred_csv"):
        resolved = manifest[column].map(lambda value: resolve_input(value, root))
        missing_paths = [str(item) for item in resolved if not item.is_file()]
        if missing_paths:
            raise FileNotFoundError(f"Manifest {column} files missing:\n" + "\n".join(missing_paths[:20]))
        manifest[f"_{column}_resolved"] = resolved

    inconsistent = manifest.groupby(["tissue", "platform"])["spatial_h5ad"].nunique()
    if (inconsistent > 1).any():
        raise ValueError("Rows for one tissue/platform must point to a single spatial_h5ad")
    return manifest.reset_index(drop=True)


def get_spatial_coordinates(spatial_path: Path) -> tuple[pd.Index, np.ndarray, str]:
    spatial = ad.read_h5ad(spatial_path, backed="r")
    try:
        cell_ids = pd.Index(spatial.obs_names.astype(str))
        if not cell_ids.is_unique:
            raise ValueError(f"Spatial cell IDs are not unique in {spatial_path}")

        for key, label in COORDINATE_FIELDS:
            if key in spatial.obsm:
                coordinates = np.asarray(spatial.obsm[key])[:, :2]
                return cell_ids, coordinates.astype(np.float64, copy=False), f'obsm["{label}"]'

        columns = set(spatial.obs.columns)
        for x_col, y_col in OBS_COORDINATE_FIELDS:
            if x_col in columns and y_col in columns:
                coordinates = spatial.obs[[x_col, y_col]].to_numpy(dtype=np.float64)
                return cell_ids, coordinates, f'obs["{x_col}", "{y_col}"]'
        raise KeyError(f"No supported spatial coordinate fields found in {spatial_path}")
    finally:
        spatial.file.close()


def make_knn_table(
    spatial_path: Path,
    query_cell_ids: set[str],
    k: int,
) -> tuple[pd.DataFrame, str, int]:
    cell_ids, coordinates, source = get_spatial_coordinates(spatial_path)
    finite = np.isfinite(coordinates).all(axis=1)
    valid_ids = cell_ids[finite]
    valid_coordinates = coordinates[finite]
    id_to_index = pd.Series(np.arange(len(valid_ids), dtype=np.int64), index=valid_ids)
    query_ids = sorted(query_cell_ids.intersection(id_to_index.index))
    if not query_ids:
        raise ValueError(f"No prediction cells overlap the spatial assay {spatial_path}")
    if len(valid_coordinates) <= k:
        raise ValueError(f"Only {len(valid_coordinates)} valid spatial cells in {spatial_path}; need more than k={k}")

    query_indices = id_to_index.loc[query_ids].to_numpy(dtype=np.int64)
    nearest = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", algorithm="auto").fit(valid_coordinates)
    distances, neighbor_indices = nearest.kneighbors(valid_coordinates[query_indices])
    medians = np.empty(len(query_ids), dtype=np.float64)
    for row, own_index in enumerate(query_indices):
        nonself = neighbor_indices[row] != own_index
        nearest_nonself = distances[row, nonself][:k]
        if nearest_nonself.size < k:
            raise RuntimeError(f"Could not find {k} non-self neighbors for cell {query_ids[row]}")
        medians[row] = np.median(nearest_nonself)

    result = pd.DataFrame({"cell_id": query_ids, "median_knn_distance": medians})
    return result, source, int((~finite).sum())


def per_cell_correlations(true_path: Path, pred_path: Path) -> pd.DataFrame:
    true = pd.read_csv(true_path, index_col=0)
    pred = pd.read_csv(pred_path, index_col=0)
    true.index = true.index.astype(str)
    pred.index = pred.index.astype(str)
    true.columns = true.columns.astype(str)
    pred.columns = pred.columns.astype(str)
    true = true.loc[~true.index.duplicated(keep="first")]
    pred = pred.loc[~pred.index.duplicated(keep="first")]
    cells = true.index.intersection(pred.index, sort=False)
    genes = true.columns.intersection(pred.columns, sort=False)
    if not len(cells) or not len(genes):
        return pd.DataFrame(columns=["cell_id", "per_cell_correlation"])

    observed = true.loc[cells, genes].to_numpy(dtype=np.float64)
    predicted = pred.loc[cells, genes].to_numpy(dtype=np.float64)
    valid = np.isfinite(observed) & np.isfinite(predicted)
    count = valid.sum(axis=1)
    observed = np.where(valid, observed, 0.0)
    predicted = np.where(valid, predicted, 0.0)
    safe_count = np.maximum(count, 1)
    sum_observed = observed.sum(axis=1)
    sum_predicted = predicted.sum(axis=1)
    covariance = (observed * predicted).sum(axis=1) - sum_observed * sum_predicted / safe_count
    variance_observed = np.maximum(np.square(observed).sum(axis=1) - np.square(sum_observed) / safe_count, 0.0)
    variance_predicted = np.maximum(np.square(predicted).sum(axis=1) - np.square(sum_predicted) / safe_count, 0.0)
    denominator = np.sqrt(variance_observed * variance_predicted)
    correlation = np.full(len(cells), np.nan, dtype=np.float64)
    np.divide(covariance, denominator, out=correlation, where=(count >= 3) & (denominator > 1e-12))
    return pd.DataFrame({"cell_id": cells.astype(str), "per_cell_correlation": correlation})


def main() -> int:
    args = parse_args()
    if args.k < 1:
        raise ValueError("--k must be >= 1")
    root = args.root_dir.resolve()
    manifest_path = args.manifest.resolve()
    manifest = read_run_manifest(manifest_path, root, args)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    existing = list(output.iterdir())
    if existing:
        raise FileExistsError(f"Output directory must be empty: {output}")

    output_rows = []
    input_hashes: dict[str, str] = {}
    dataset_map = manifest.groupby(["tissue", "platform"], sort=False)
    distances_by_dataset: dict[tuple[str, str], pd.DataFrame] = {}
    dataset_records = []

    for (tissue, platform_name), rows in dataset_map:
        spatial_path = Path(rows.iloc[0]["_spatial_h5ad_resolved"])
        all_ids: set[str] = set()
        for _, row in rows.iterrows():
            true_path = Path(row["_true_csv_resolved"])
            pred_path = Path(row["_pred_csv_resolved"])
            true_ids = pd.read_csv(true_path, usecols=[0], dtype=str).iloc[:, 0].dropna().astype(str)
            pred_ids = pd.read_csv(pred_path, usecols=[0], dtype=str).iloc[:, 0].dropna().astype(str)
            all_ids.update(set(true_ids).intersection(pred_ids))

        distance_table, coordinate_source, invalid_count = make_knn_table(spatial_path, all_ids, args.k)
        distances_by_dataset[(tissue, platform_name)] = distance_table
        dataset_records.append({
            "tissue": tissue,
            "platform": platform_name,
            "k": args.k,
            "coordinate_source": coordinate_source,
            "n_prediction_cells_with_distances": int(len(distance_table)),
            "n_spatial_cells_excluded_for_invalid_coordinates": invalid_count,
            "spatial_h5ad": str(spatial_path),
        })
        print(f"{tissue} / {platform_name}: distances for {len(distance_table):,} union cells", flush=True)

    per_cell_path = output / "per_cell_knn_performance.csv"
    for _, row in manifest.iterrows():
        true_path = Path(row["_true_csv_resolved"])
        pred_path = Path(row["_pred_csv_resolved"])
        scores = per_cell_correlations(true_path, pred_path)
        scores = scores.merge(
            distances_by_dataset[(row["tissue"], row["platform"])],
            on="cell_id",
            how="inner",
            validate="one_to_one",
        )
        scores.insert(0, "tool", row["tool"])
        scores.insert(0, "platform", row["platform"])
        scores.insert(0, "tissue", row["tissue"])
        scores.to_csv(per_cell_path, mode="a", header=not per_cell_path.exists(), index=False)
        output_rows.append({
            "tissue": row["tissue"],
            "platform": row["platform"],
            "tool": row["tool"],
            "n_cells_scored": int(scores.shape[0]),
            "spatial_h5ad": row["spatial_h5ad"],
            "true_csv": row["true_csv"],
            "pred_csv": row["pred_csv"],
        })
        print(f"{row['tissue']} / {row['platform']} / {row['tool']}: scored {len(scores):,} cells", flush=True)
        if args.hash_inputs:
            for path in (Path(row["_spatial_h5ad_resolved"]), true_path, pred_path):
                if str(path) not in input_hashes:
                    input_hashes[str(path)] = sha256(path)

    pd.DataFrame(output_rows).to_csv(output / "bench_manifest.csv", index=False)
    metadata_record = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": sys.argv,
        "python": sys.version,
        "platform_info": platform.platform(),
        "package_versions": {
            name: metadata.version(name) for name in ("anndata", "numpy", "pandas", "scikit-learn")
        },
        "run_index": str(manifest_path),
        "root_dir": str(root),
        "k": args.k,
        "distance_metric": "euclidean",
        "distance_summary": "median distance to k nearest non-self spatial cells",
        "per_cell_correlation": "Pearson correlation across genes shared by the truth and prediction matrices, per shared cell; undefined for fewer than three finite values or constant vectors",
        "datasets": dataset_records,
        "runs": output_rows,
        "input_sha256": input_hashes if args.hash_inputs else None,
        "outputs": ["bench_manifest.csv", "per_cell_knn_performance.csv", "figure4g_run_manifest.json"],
    }
    (output / "figure4g_run_manifest.json").write_text(json.dumps(metadata_record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Figure 4G input table: {per_cell_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
