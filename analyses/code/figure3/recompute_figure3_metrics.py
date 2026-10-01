#!/usr/bin/env python3
"""Recompute Figure 3 correlation, recall, and normalized-RMSE tables.

The input CSV manifest has one row per tissue/platform/method and columns
``tissue,platform,model,true_csv,pred_csv``. ``feature_type`` is optional for
gene-level methods, but must be supplied for PASTA or selected with
``--default-pasta-feature-type`` because manuscript-era PASTA tables may
contain pathways while newer benchmark runs can contain genes.

The calculations mirror the local manuscript analysis scripts: use the first
10,000 CSV rows; correlate each matched feature on the 75% of finite cell
pairs with the smallest squared prediction error; calculate strict L1000-style
recall against the pooled finite off-diagonal feature correlations; and divide
per-feature RMSE by the population SD of the paired true values. Output files
are written in the directory layout consumed by the Figure 3 R plotting script.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform as platform_module
import sys
from importlib import metadata

import numpy as np
import pandas as pd


TISSUE_LABELS = {
    "brain normal": "Brain Normal",
    "skin cancer": "Skin Cancer",
    "breast cancer": "Breast Cancer",
    "colon cancer": "Colon Cancer",
    "lung normal": "Lung Normal",
    "ovarian cancer": "Ovarian Cancer",
    "prostate normal": "Prostate Normal",
}
TISSUE_ORDER = tuple(TISSUE_LABELS.values())
REQUIRED_COLUMNS = ("tissue", "platform", "true_csv", "pred_csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--rmse-manifest",
        type=Path,
        help="Optional metric-input override manifest used only for RMSE (e.g., manuscript PASTA pathway outputs).",
    )
    parser.add_argument(
        "--recall-manifest",
        type=Path,
        help="Optional metric-input override manifest used only for recall (e.g., gene-level PASTA outputs).",
    )
    parser.add_argument("--root-dir", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=10_000)
    parser.add_argument("--tissue", action="append", help="Exact tissue label/code; may be repeated.")
    parser.add_argument("--platform", action="append", help="Xenium, Visium, or Visium HD; may be repeated.")
    parser.add_argument("--model", action="append", help="Exact model label; may be repeated.")
    parser.add_argument(
        "--default-pasta-feature-type",
        choices=("gene", "pathway"),
        help="Required only when a PASTA manifest row omits feature_type.",
    )
    parser.add_argument("--hash-inputs", action="store_true")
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


def canonical_platform(value: str) -> str:
    normalized = value.strip().lower()
    if normalized == "xenium":
        return "Xenium"
    if normalized in {"visium", "visium hd"}:
        return "Visium"
    raise ValueError(f"Unsupported platform label: {value!r}")


def canonical_tissue(value: str) -> str:
    key = " ".join(value.strip().lower().replace("_", " ").split())
    return TISSUE_LABELS.get(key, value.strip())


def read_manifest(path: Path, root: Path, args: argparse.Namespace) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Run manifest not found: {path}")
    manifest = pd.read_csv(path, dtype=str).fillna("")
    if "model" not in manifest and "tool" in manifest:
        manifest = manifest.rename(columns={"tool": "model"})
    missing = set(REQUIRED_COLUMNS + ("model",)).difference(manifest.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    for column in REQUIRED_COLUMNS + ("model",):
        if (manifest[column].str.strip() == "").any():
            raise ValueError(f"Manifest column {column!r} contains blank values")

    manifest["tissue"] = manifest["tissue"].map(canonical_tissue)
    manifest["platform"] = manifest["platform"].map(canonical_platform)
    manifest["model"] = manifest["model"].str.strip().replace({"GraphST": "Graph ST"})
    for selector, column, normalizer in (
        (args.tissue, "tissue", canonical_tissue),
        (args.platform, "platform", canonical_platform),
        (args.model, "model", lambda value: value.strip().replace("GraphST", "Graph ST")),
    ):
        if selector:
            selected = {normalizer(value) for value in selector}
            manifest = manifest[manifest[column].isin(selected)]
    if manifest.empty:
        raise ValueError("No run-manifest rows remain after applying filters")

    if "feature_type" not in manifest:
        manifest["feature_type"] = ""
    manifest["feature_type"] = manifest["feature_type"].str.strip().str.lower()
    for index, row in manifest.iterrows():
        if row["feature_type"]:
            continue
        if row["model"] == "PASTA":
            if not args.default_pasta_feature_type:
                raise ValueError(
                    "PASTA feature_type must be explicit ('gene' or 'pathway'); set the manifest column "
                    "or pass --default-pasta-feature-type after confirming the source CSV type."
                )
            manifest.at[index, "feature_type"] = args.default_pasta_feature_type
        else:
            manifest.at[index, "feature_type"] = "gene"
    if not manifest["feature_type"].isin(["gene", "pathway"]).all():
        raise ValueError("feature_type values must be 'gene' or 'pathway'")

    if manifest.duplicated(["tissue", "platform", "model"]).any():
        raise ValueError("Manifest has duplicate tissue/platform/model rows")

    for column in ("true_csv", "pred_csv"):
        resolved = manifest[column].map(lambda value: resolve_input(value, root))
        missing_paths = [str(item) for item in resolved if not item.is_file()]
        if missing_paths:
            raise FileNotFoundError(f"Manifest {column} files missing:\n" + "\n".join(missing_paths[:20]))
        manifest[f"_{column}_resolved"] = resolved
    type_counts = manifest.groupby(["platform", "model"])["feature_type"].nunique()
    if (type_counts > 1).any():
        raise ValueError("A model/platform must use one feature_type across all tissues")
    return manifest.reset_index(drop=True)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid].astype(np.float64, copy=False)
    y = y[valid].astype(np.float64, copy=False)
    if x.size < 2:
        return np.nan
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = np.sqrt(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered))
    if denominator <= 1e-12:
        return np.nan
    return float(np.dot(x_centered, y_centered) / denominator)


def pairwise_feature_correlations(true_values: np.ndarray, pred_values: np.ndarray) -> np.ndarray:
    n_features = true_values.shape[1]
    if np.isfinite(true_values).all() and np.isfinite(pred_values).all():
        true_centered = true_values - true_values.mean(axis=0, keepdims=True)
        pred_centered = pred_values - pred_values.mean(axis=0, keepdims=True)
        true_norm = np.sqrt(np.square(true_centered).sum(axis=0))
        pred_norm = np.sqrt(np.square(pred_centered).sum(axis=0))
        denominator = true_norm[:, None] * pred_norm[None, :]
        similarity = np.full((n_features, n_features), np.nan, dtype=np.float64)
        np.divide(true_centered.T @ pred_centered, denominator, out=similarity, where=denominator > 1e-12)
        return similarity

    similarity = np.full((n_features, n_features), np.nan, dtype=np.float64)
    for true_index in range(n_features):
        for pred_index in range(n_features):
            similarity[true_index, pred_index] = safe_pearson(
                true_values[:, true_index], pred_values[:, pred_index]
            )
    return similarity


def per_feature_metrics(true_path: Path, pred_path: Path, max_rows: int) -> tuple[pd.DataFrame, int]:
    truth = pd.read_csv(true_path, index_col=0, nrows=max_rows)
    prediction = pd.read_csv(pred_path, index_col=0, nrows=max_rows)
    for frame in (truth, prediction):
        frame.index = frame.index.astype(str)
        frame.columns = frame.columns.astype(str)
        if not frame.index.is_unique or not frame.columns.is_unique:
            raise ValueError(f"Duplicate cell or feature labels in {true_path.name} / {pred_path.name}")
    cells = truth.index.intersection(prediction.index, sort=False)
    features = truth.columns.intersection(prediction.columns, sort=False)
    if len(cells) < 2 or len(features) < 2:
        raise ValueError(f"Need at least two shared cells and features in {true_path} and {pred_path}")

    observed = truth.loc[cells, features].to_numpy(dtype=np.float64)
    predicted = prediction.loc[cells, features].to_numpy(dtype=np.float64)
    n_features = observed.shape[1]
    recall_similarity = pairwise_feature_correlations(observed, predicted)
    matched = np.diag(recall_similarity)
    off_diagonal = recall_similarity[~np.eye(n_features, dtype=bool)]
    null = np.sort(off_diagonal[np.isfinite(off_diagonal)])
    recall = np.full(n_features, np.nan, dtype=np.float64)
    if null.size:
        finite_matched = np.isfinite(matched)
        recall[finite_matched] = np.searchsorted(null, matched[finite_matched], side="left") / null.size

    records: list[dict[str, object]] = []
    best_cell_count = int(observed.shape[0] * 0.75)
    for index, feature in enumerate(features):
        valid = np.isfinite(observed[:, index]) & np.isfinite(predicted[:, index])
        x = observed[valid, index]
        y = predicted[valid, index]
        if x.size:
            rmse = float(np.sqrt(np.mean(np.square(y - x))))
            true_sd = float(np.std(x, ddof=0))
            normalized_rmse = rmse / true_sd if true_sd > 1e-12 else np.nan
        else:
            rmse = true_sd = normalized_rmse = np.nan

        score = np.nan
        keep = min(best_cell_count, x.size)
        if keep >= 2 and np.std(x) > 1e-12 and np.std(y) > 1e-12:
            order = np.argsort(np.square(y - x), kind="stable")[:keep]
            score = safe_pearson(x[order], y[order])
        records.append({
            "gene": feature,
            "n_values": int(x.size),
            "corr": score,
            "recall": recall[index],
            "rmse": rmse,
            "true_sd": true_sd,
            "normalized_rmse": normalized_rmse,
        })
    return pd.DataFrame(records), int(len(cells))


def add_all_tissue_recall_rows(
    recall_values: pd.DataFrame, complete_models: set[tuple[str, str]]
) -> pd.DataFrame:
    expanded = [recall_values]
    for platform, model in sorted(complete_models):
        subset = recall_values[
            (recall_values["platform"] == platform) & (recall_values["model"] == model)
        ]
        means = subset.groupby("gene", sort=False, as_index=False)["recall"].mean()
        means = means[np.isfinite(means["recall"])].copy()
        means["platform"] = platform
        means["model"] = model
        means["tissue"] = "All tissues"
        expanded.append(means[["platform", "tissue", "model", "gene", "recall"]])
    return pd.concat(expanded, ignore_index=True)


def percentile_table(recall_values: pd.DataFrame, complete_models: set[tuple[str, str]]) -> pd.DataFrame:
    all_values = add_all_tissue_recall_rows(recall_values, complete_models)
    rows = []
    for (platform, tissue, model), group in all_values.groupby(["platform", "tissue", "model"], sort=False):
        values = group.loc[np.isfinite(group["recall"]), "recall"].to_numpy(dtype=np.float64)
        if values.size:
            p10, p25, median, p75, p90 = np.quantile(values, [0.10, 0.25, 0.50, 0.75, 0.90], method="linear")
            rows.append({
                "platform": platform,
                "tissue": tissue,
                "model": model,
                "n_features": int(values.size),
                "p10": p10,
                "p25": p25,
                "median": median,
                "p75": p75,
                "p90": p90,
            })
    return pd.DataFrame(rows)


def rmse_summary(metrics: pd.DataFrame, platform: str, complete_models: set[tuple[str, str]]) -> pd.DataFrame:
    grouped = []
    for (tissue, model, feature_type), group in metrics.groupby(["tissue", "model", "feature_type"], sort=False):
        rmse_values = group.loc[np.isfinite(group["rmse"]), "rmse"]
        normalized = group.loc[np.isfinite(group["normalized_rmse"]), "normalized_rmse"]
        grouped.append({
            "tissue": tissue,
            "model": model,
            "feature_type": feature_type,
            "n_features": int(len(group)),
            "n_normalized_features": int(len(normalized)),
            "median_rmse": float(rmse_values.median()) if len(rmse_values) else np.nan,
            "median_normalized_rmse": float(normalized.median()) if len(normalized) else np.nan,
            "aggregation": "median across features",
        })
    summary = pd.DataFrame(grouped)
    combined = []
    for model in sorted({model for platform_name, model in complete_models if platform_name == platform}):
        subset = summary[summary["model"] == model]
        for feature_type, group in subset.groupby("feature_type", sort=False):
            if set(group["tissue"]) != set(TISSUE_ORDER):
                continue
            combined.append({
                "tissue": "Mean across tissues",
                "model": model,
                "feature_type": feature_type,
                "n_features": int(group["n_features"].sum()),
                "n_normalized_features": int(group["n_normalized_features"].sum()),
                "median_rmse": float(group["median_rmse"].mean()),
                "median_normalized_rmse": float(group["median_normalized_rmse"].mean()),
                "aggregation": "mean of tissue medians",
            })
    return pd.concat([summary, pd.DataFrame(combined)], ignore_index=True)


def output_paths(root: Path, platform: str) -> dict[str, Path]:
    prefix = "xenium" if platform == "Xenium" else "visium"
    correlation_dir = root / ("xenium_bat_results" if platform == "Xenium" else "visium_results")
    return {
        "correlation": correlation_dir / "per_gene_correlation_values.csv",
        "recall": root / f"{prefix}_recall_results" / "recall_values.csv",
        "recall_intervals": root / f"{prefix}_recall_interval_results" / "recall_percentile_summary.csv",
        "rmse": root / f"{prefix}_rmse_results" / "rmse_summary.csv",
        "features": root / f"{prefix}_metrics" / "per_feature_metrics.csv",
    }


def main() -> int:
    args = parse_args()
    if args.max_rows < 2:
        raise ValueError("--max-rows must be >= 2")
    root = args.root_dir.resolve()
    manifest = read_manifest(args.manifest.resolve(), root, args)
    rmse_manifest = (
        read_manifest(args.rmse_manifest.resolve(), root, args)
        if args.rmse_manifest
        else None
    )
    recall_manifest = (
        read_manifest(args.recall_manifest.resolve(), root, args)
        if args.recall_manifest
        else None
    )
    primary_keys = set(zip(manifest["tissue"], manifest["platform"], manifest["model"]))
    override_keys: set[tuple[str, str, str]] = set()
    if rmse_manifest is not None:
        override_keys = set(
            zip(rmse_manifest["tissue"], rmse_manifest["platform"], rmse_manifest["model"])
        )
        unexpected = override_keys.difference(primary_keys)
        if unexpected:
            raise ValueError(
                "RMSE override rows must match a tissue/platform/model in the primary manifest; "
                f"unmatched rows: {sorted(unexpected)}"
            )
    recall_override_keys: set[tuple[str, str, str]] = set()
    if recall_manifest is not None:
        recall_override_keys = set(
            zip(recall_manifest["tissue"], recall_manifest["platform"], recall_manifest["model"])
        )
        unexpected = recall_override_keys.difference(primary_keys)
        if unexpected:
            raise ValueError(
                "Recall override rows must match a tissue/platform/model in the primary manifest; "
                f"unmatched rows: {sorted(unexpected)}"
            )
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output}")

    run_records = []
    input_hashes: dict[str, str] = {}
    metrics_by_platform: dict[str, list[pd.DataFrame]] = {"Xenium": [], "Visium": []}
    recall_by_platform: dict[str, list[pd.DataFrame]] = {"Xenium": [], "Visium": []}
    recall_override_by_platform: dict[str, list[pd.DataFrame]] = {"Xenium": [], "Visium": []}
    rmse_override_by_platform: dict[str, list[pd.DataFrame]] = {"Xenium": [], "Visium": []}
    complete_models: set[tuple[str, str]] = set()

    for (platform_name, model), rows in manifest.groupby(["platform", "model"], sort=False):
        if set(rows["tissue"]) == set(TISSUE_ORDER):
            complete_models.add((platform_name, model))

    for _, row in manifest.iterrows():
        true_path = Path(row["_true_csv_resolved"])
        pred_path = Path(row["_pred_csv_resolved"])
        feature_metrics, aligned_cell_count = per_feature_metrics(true_path, pred_path, args.max_rows)
        feature_metrics.insert(0, "feature_type", row["feature_type"])
        feature_metrics.insert(0, "model", row["model"])
        feature_metrics.insert(0, "platform", row["platform"])
        feature_metrics.insert(0, "tissue", row["tissue"])
        metrics_by_platform[row["platform"]].append(feature_metrics)
        recall_by_platform[row["platform"]].append(
            feature_metrics[["platform", "tissue", "model", "gene", "recall"]]
        )
        run_records.append({
            "metric_role": "correlation_recall_and_default_rmse",
            "tissue": row["tissue"],
            "platform": row["platform"],
            "model": row["model"],
            "feature_type": row["feature_type"],
            "n_aligned_cells": aligned_cell_count,
            "n_features_scored": int(feature_metrics.shape[0]),
            "true_csv": str(true_path),
            "pred_csv": str(pred_path),
        })
        if args.hash_inputs:
            for path in (true_path, pred_path):
                if str(path) not in input_hashes:
                    input_hashes[str(path)] = sha256(path)
        print(
            f"{row['tissue']} / {row['platform']} / {row['model']}: "
            f"{len(feature_metrics):,} features from {true_path.name}",
            flush=True,
        )

    if rmse_manifest is not None:
        for _, row in rmse_manifest.iterrows():
            true_path = Path(row["_true_csv_resolved"])
            pred_path = Path(row["_pred_csv_resolved"])
            feature_metrics, aligned_cell_count = per_feature_metrics(true_path, pred_path, args.max_rows)
            feature_metrics.insert(0, "feature_type", row["feature_type"])
            feature_metrics.insert(0, "model", row["model"])
            feature_metrics.insert(0, "platform", row["platform"])
            feature_metrics.insert(0, "tissue", row["tissue"])
            # These rows are an explicit RMSE-only input source. Keep their
            # feature metrics in the audit table, but do not imply that their
            # correlation or recall values were used in Figure 3A-B.
            feature_metrics["corr"] = np.nan
            feature_metrics["recall"] = np.nan
            rmse_override_by_platform[row["platform"]].append(feature_metrics)
            run_records.append({
                "metric_role": "rmse_override",
                "tissue": row["tissue"],
                "platform": row["platform"],
                "model": row["model"],
                "feature_type": row["feature_type"],
                "n_aligned_cells": aligned_cell_count,
                "n_features_scored": int(feature_metrics.shape[0]),
                "true_csv": str(true_path),
                "pred_csv": str(pred_path),
            })
            if args.hash_inputs:
                for path in (true_path, pred_path):
                    if str(path) not in input_hashes:
                        input_hashes[str(path)] = sha256(path)
            print(
                f"{row['tissue']} / {row['platform']} / {row['model']}: "
                f"RMSE override ({row['feature_type']}) from {true_path.name}",
                flush=True,
            )

    if recall_manifest is not None:
        for _, row in recall_manifest.iterrows():
            true_path = Path(row["_true_csv_resolved"])
            pred_path = Path(row["_pred_csv_resolved"])
            feature_metrics, aligned_cell_count = per_feature_metrics(true_path, pred_path, args.max_rows)
            recall_override_by_platform[row["platform"]].append(
                feature_metrics[["gene", "recall"]].assign(
                    platform=row["platform"], tissue=row["tissue"], model=row["model"]
                )[["platform", "tissue", "model", "gene", "recall"]]
            )
            run_records.append({
                "metric_role": "recall_override",
                "tissue": row["tissue"],
                "platform": row["platform"],
                "model": row["model"],
                "feature_type": row["feature_type"],
                "n_aligned_cells": aligned_cell_count,
                "n_features_scored": int(feature_metrics.shape[0]),
                "true_csv": str(true_path),
                "pred_csv": str(pred_path),
            })
            if args.hash_inputs:
                for path in (true_path, pred_path):
                    if str(path) not in input_hashes:
                        input_hashes[str(path)] = sha256(path)
            print(
                f"{row['tissue']} / {row['platform']} / {row['model']}: "
                f"recall override ({row['feature_type']}) from {true_path.name}",
                flush=True,
            )

    output_records = []
    for platform_name in ("Xenium", "Visium"):
        if not metrics_by_platform[platform_name]:
            continue
        metrics = pd.concat(metrics_by_platform[platform_name], ignore_index=True)
        recall_values = pd.concat(recall_by_platform[platform_name], ignore_index=True)
        if recall_override_by_platform[platform_name]:
            overrides = pd.concat(recall_override_by_platform[platform_name], ignore_index=True)
            override_models = set(overrides["model"])
            recall_values = pd.concat(
                (recall_values[~recall_values["model"].isin(override_models)], overrides),
                ignore_index=True,
            )
        rmse_metrics = metrics
        if rmse_override_by_platform[platform_name]:
            overrides = pd.concat(rmse_override_by_platform[platform_name], ignore_index=True)
            override_models = set(overrides["model"])
            retained = metrics[~metrics["model"].isin(override_models)]
            rmse_metrics = pd.concat((retained, overrides), ignore_index=True)
            metrics = pd.concat((metrics, overrides), ignore_index=True)
        complete = {entry for entry in complete_models if entry[0] == platform_name}
        intervals = percentile_table(recall_values, complete)
        recall_values_with_all_tissues = add_all_tissue_recall_rows(recall_values, complete)
        summary = rmse_summary(rmse_metrics, platform_name, complete)
        paths = output_paths(output, platform_name)
        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)

        correlation = metrics.loc[np.isfinite(metrics["corr"]), ["tissue", "model", "gene", "corr"]].copy()
        correlation.insert(3, "level", "per_gene")
        recall_export = recall_values_with_all_tissues.loc[
            np.isfinite(recall_values_with_all_tissues["recall"])
        ].copy()
        intervals_export = intervals.drop(columns=["platform"])
        for name, frame in (
            ("correlation", correlation),
            ("recall", recall_export.drop(columns=["platform"])),
            ("recall_intervals", intervals_export),
            ("rmse", summary),
            ("features", metrics),
        ):
            frame.to_csv(paths[name], index=False)
            output_records.append(str(paths[name]))

    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": sys.argv,
        "python": sys.version,
        "platform_info": platform_module.platform(),
        "package_versions": {
            name: metadata.version(name) for name in ("numpy", "pandas")
        },
        "run_index": str(args.manifest.resolve()),
        "rmse_override_index": str(args.rmse_manifest.resolve()) if args.rmse_manifest else None,
        "recall_override_index": str(args.recall_manifest.resolve()) if args.recall_manifest else None,
        "root_dir": str(root),
        "max_rows": args.max_rows,
        "correlation_definition": "Pearson r over up to floor(0.75*n_aligned_cells) finite paired observations with the smallest squared prediction error; ties preserve input order",
        "recall_definition": "For each matched feature, fraction of all finite off-diagonal true-feature/predicted-feature Pearson correlations strictly below its matched correlation",
        "rmse_definition": "Per-feature RMSE divided by population SD of paired true values; tissue summaries are medians across features; mean-across-tissues rows average tissue medians",
        "recall_override_definition": (
            "When supplied, recall values for each overridden tissue/platform/model are computed from the override manifest; "
            "correlation and RMSE continue to use the primary and RMSE manifests."
        ),
        "complete_tissue_models_with_all_tissues_rows": [
            {"platform": platform_name, "model": model} for platform_name, model in sorted(complete_models)
        ],
        "runs": run_records,
        "input_sha256": input_hashes if args.hash_inputs else None,
        "outputs": output_records + ["figure3_run_manifest.json"],
    }
    (output / "figure3_run_manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Figure 3 metric tables and run record under {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
