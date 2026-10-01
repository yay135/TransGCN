#!/usr/bin/env python3
"""Summarize and plot inference-only TransGCN masking experiments.

Expected input layout::

    inference_masking_results/
      brain_xenium/mask_10pct/
      brain_xenium/mask_20pct/
      ...

For each masking level, this script reads the paired ``X_true_masked`` and
``X_pred_masked`` CSV files produced by the original TransGCN ``test.py``.

Metrics:
  * mean per-gene Pearson correlation, using the same best-75% cell-pair
    selection used by the main benchmark plot;
  * median per-gene normalized RMSE, where nRMSE = RMSE / true-gene SD;
  * mean per-gene L1000-style recall: the fraction of unmatched gene-pair
    correlations below each matched-gene correlation.

The additional threshold-based recall columns are retained for diagnostic use,
but ``per_gene_recall`` is the main-benchmark-compatible value.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


TISSUE_LABELS = {
    "brain": "Brain normal",
    "prostate": "Prostate normal",
    "skin": "Skin cancer",
    "lung": "Lung normal",
    "breast": "Breast cancer",
    "ovarian": "Ovarian cancer",
    "colon": "Colon cancer",
}

METRIC_COLUMNS = {
    "per_gene_correlation": "Mean gene Pearson r",
    "normalized_rmse": "Median normalized RMSE",
    "per_gene_recall": "Mean L1000-style recall",
}
MARKERS = {
    "per_gene_correlation": "o",
    "normalized_rmse": "^",
    "per_gene_recall": "s",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create masking-sensitivity metric tables and line plots."
    )
    parser.add_argument(
        "--input_dir",
        default="inference_masking_results",
        help="Root directory containing <tissue>_<platform>/mask_*pct directories.",
    )
    parser.add_argument(
        "--output_dir",
        default="masking_metric_plots",
        help="Directory for metric tables and figures.",
    )
    parser.add_argument(
        "--summary_csv",
        default=None,
        help="Reuse an existing masking_summary_metrics.csv and redraw only the plot.",
    )
    parser.add_argument(
        "--recall_threshold",
        type=float,
        default=0.30,
        help="Pearson-r threshold plotted as per-gene recall; default: 0.30.",
    )
    parser.add_argument(
        "--normalizer",
        choices=["std", "range", "mean"],
        default="std",
        help="Ground-truth scale used for normalized RMSE; default: std.",
    )
    return parser.parse_args()


def find_prediction_pair(level_dir: Path) -> tuple[Path, Path]:
    true_files = sorted(level_dir.glob("X_true_masked_transgcn*.csv"))
    pred_files = sorted(level_dir.glob("X_pred_masked_transgcn*.csv"))
    true_by_pred = {path.name.replace("X_true_", "X_pred_", 1): path for path in true_files}
    for pred_path in reversed(pred_files):
        true_path = true_by_pred.get(pred_path.name)
        if true_path is not None:
            return true_path, pred_path
    raise FileNotFoundError(f"No paired X_true/X_pred TransGCN files found in {level_dir}")


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def main_benchmark_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Match the main plot: correlate the best 75%% cell pairs per gene."""
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if x.size < 2 or np.std(x, ddof=1) <= 1e-12 or np.std(y, ddof=1) <= 1e-12:
        return np.nan
    keep = max(1, int(x.size * 0.75))
    order = np.argsort(np.square(x - y), kind="stable")[:keep]
    return safe_pearson(x[order], y[order])


def pairwise_gene_correlation(true_values: np.ndarray, pred_values: np.ndarray) -> np.ndarray:
    """Return R(true gene, predicted gene), matching R's pairwise-complete cor."""
    n_genes = true_values.shape[1]
    matrix = np.full((n_genes, n_genes), np.nan, dtype=float)
    for i in range(n_genes):
        for j in range(n_genes):
            valid = np.isfinite(true_values[:, i]) & np.isfinite(pred_values[:, j])
            if valid.sum() >= 2:
                matrix[i, j] = safe_pearson(true_values[valid, i], pred_values[valid, j])
    return matrix


def main_benchmark_recall(true_values: np.ndarray, pred_values: np.ndarray) -> np.ndarray:
    """L1000-style gene recall against the global unmatched-gene null."""
    similarity = pairwise_gene_correlation(true_values, pred_values)
    n_genes = similarity.shape[0]
    if n_genes < 2:
        return np.full(n_genes, np.nan)
    true_scores = np.diag(similarity).copy()
    null_mask = ~np.eye(n_genes, dtype=bool)
    null = similarity[null_mask]
    null = null[np.isfinite(null)]
    recalls = np.full(n_genes, np.nan)
    if null.size == 0:
        return recalls
    valid = np.isfinite(true_scores)
    recalls[valid] = (null[None, :] < true_scores[valid, None]).mean(axis=1)
    return recalls


def calculate_per_gene_metrics(
    true_path: Path,
    pred_path: Path,
    recall_threshold: float,
    normalizer: str,
) -> pd.DataFrame:
    true_df = pd.read_csv(true_path, index_col=0)
    pred_df = pd.read_csv(pred_path, index_col=0)
    rows = true_df.index.intersection(pred_df.index)
    genes = true_df.columns.intersection(pred_df.columns)
    if len(rows) == 0 or len(genes) == 0:
        raise ValueError(f"No common rows or genes in {true_path} and {pred_path}")

    true_values = true_df.loc[rows, genes].to_numpy(dtype=float)
    pred_values = pred_df.loc[rows, genes].to_numpy(dtype=float)
    recalls = main_benchmark_recall(true_values, pred_values)
    records = []
    for j, gene in enumerate(genes):
        valid = np.isfinite(true_values[:, j]) & np.isfinite(pred_values[:, j])
        if not valid.any():
            continue
        y_true = true_values[valid, j]
        y_pred = pred_values[valid, j]
        error = y_pred - y_true
        rmse = float(np.sqrt(np.mean(np.square(error))))
        true_std = float(np.std(y_true))
        true_range = float(np.max(y_true) - np.min(y_true))
        true_mean_abs = float(np.mean(np.abs(y_true)))
        if normalizer == "std":
            scale = true_std
        elif normalizer == "range":
            scale = true_range
        else:
            scale = true_mean_abs
        normalized_rmse = rmse / scale if scale > 0 else np.nan
        correlation = main_benchmark_correlation(y_true, y_pred)
        all_cell_correlation = safe_pearson(y_true, y_pred)
        records.append(
            {
                "gene": gene,
                "n_values": int(valid.sum()),
                "pearson_r": correlation,
                "pearson_r_all_cells": all_cell_correlation,
                "benchmark_recall": recalls[j],
                "rmse": rmse,
                "normalization_scale": scale,
                "normalized_rmse": normalized_rmse,
                "recall_threshold": recall_threshold,
                "recalled": bool(np.isfinite(correlation) and correlation > recall_threshold),
            }
        )
    return pd.DataFrame(records)


def summarize_gene_metrics(
    gene_metrics: pd.DataFrame,
    tissue: str,
    platform: str,
    masking_percent: int,
    recall_threshold: float,
    normalizer: str,
) -> dict[str, float | int | str]:
    corr = gene_metrics["pearson_r"].dropna()
    nrmse = gene_metrics["normalized_rmse"].dropna()
    recall = gene_metrics["benchmark_recall"].dropna()
    if corr.empty:
        raise ValueError(f"No valid per-gene correlations for {tissue} {platform} {masking_percent}%")
    return {
        "tissue": tissue,
        "platform": platform,
        "dataset": f"{tissue} — {platform}",
        "masking_percent": masking_percent,
        "n_genes_scored": int(len(gene_metrics)),
        "per_gene_correlation": float(corr.mean()),
        "normalized_rmse": float(nrmse.median()) if not nrmse.empty else np.nan,
        "normalized_rmse_mean": float(nrmse.mean()) if not nrmse.empty else np.nan,
        "per_gene_recall": float(recall.mean()) if not recall.empty else np.nan,
        "recall_r_gt_0_3": float(np.mean(corr > 0.30)),
        "recall_r_gt_0_5": float(np.mean(corr > 0.50)),
        "recall_r_gt_0_95": float(np.mean(corr > 0.95)),
        "recall_threshold": recall_threshold,
        "normalizer": normalizer,
    }


def discover_dataset_dirs(input_dir: Path) -> list[tuple[str, str, Path]]:
    found = []
    for dataset_dir in sorted(path for path in input_dir.iterdir() if path.is_dir()):
        match = re.match(r"^(.+)_(xenium|visium)$", dataset_dir.name)
        if not match:
            continue
        tissue_key, platform = match.groups()
        tissue = TISSUE_LABELS.get(tissue_key, tissue_key.replace("_", " ").title())
        found.append((tissue, platform.title(), dataset_dir))
    return found


def make_plot(summary: pd.DataFrame, output_path: Path) -> None:
    # Increase all textual plot elements by 50% for presentation figures.
    title_size = 12
    axis_label_size = 9
    tick_label_size = 8
    legend_text_size = 7.5

    platforms = [platform for platform in ["Xenium", "Visium"] if platform in set(summary["platform"])]
    if not platforms:
        platforms = sorted(summary["platform"].unique())
    tissues = list(dict.fromkeys(summary["tissue"].tolist()))
    colors = dict(zip(tissues, plt.get_cmap("tab10").colors[: len(tissues)]))
    fig, axes = plt.subplots(1, len(platforms), figsize=(7, 5), sharey=False)
    axes = np.atleast_1d(axes)

    for panel_index, (ax, platform) in enumerate(zip(axes, platforms)):
        platform_df = summary[summary["platform"] == platform]
        for tissue in tissues:
            tissue_df = platform_df[platform_df["tissue"] == tissue].sort_values("masking_percent")
            if tissue_df.empty:
                continue
            for metric, label in METRIC_COLUMNS.items():
                ax.plot(
                    tissue_df["masking_percent"],
                    tissue_df[metric],
                    color=colors[tissue],
                    marker=MARKERS[metric],
                    linewidth=1.5,
                    markersize=6,
                    label=tissue,
                )

        # Mean across the available tissues at each masking level.  The
        # dashed black lines distinguish platform-level averages from tissue
        # trajectories while retaining each metric's marker shape.
        average_df = platform_df.groupby("masking_percent", as_index=False)[
            list(METRIC_COLUMNS)
        ].mean(numeric_only=True)
        for metric in METRIC_COLUMNS:
            ax.plot(
                average_df["masking_percent"],
                average_df[metric],
                color="black",
                linestyle="--",
                marker=MARKERS[metric],
                linewidth=2.2,
                markersize=7,
                markerfacecolor="white",
                markeredgecolor="black",
            )
        ax.set_title(platform, fontsize=title_size)
        ax.set_xlabel("Masked predictor genes (%)", fontsize=axis_label_size)
        ax.set_xticks(sorted(summary["masking_percent"].unique()))
        ax.tick_params(axis="both", labelsize=tick_label_size)
        ax.grid(True, alpha=0.25)
        if panel_index == 0:
            ax.set_ylabel("Metric value", fontsize=axis_label_size)

    color_handles = [Line2D([0], [0], color=colors[tissue], lw=2, label=tissue) for tissue in tissues]
    metric_handles = [
        Line2D([0], [0], color="black", marker=MARKERS[metric], lw=1.5, label=label)
        for metric, label in METRIC_COLUMNS.items()
    ]
    average_handle = Line2D(
        [0],
        [0],
        color="black",
        linestyle="--",
        linewidth=2.2,
        label="Mean across tissues",
    )
    fig.legend(
        handles=color_handles + metric_handles + [average_handle],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        frameon=False,
        prop={"size": legend_text_size},
    )
    fig.suptitle(
        "TransGCN masking sensitivity",
        y=0.96,
        fontsize=title_size,
    )
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.28, top=0.87, wspace=0.12)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not 0.0 < args.recall_threshold <= 1.0:
        raise ValueError("--recall_threshold must be in (0, 1].")
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.summary_csv:
        summary_path = Path(args.summary_csv).resolve()
        if not summary_path.is_file():
            raise FileNotFoundError(f"Summary CSV not found: {summary_path}")
        summary = pd.read_csv(summary_path)
        required_columns = {"tissue", "platform", "masking_percent", *METRIC_COLUMNS}
        missing_columns = sorted(required_columns - set(summary.columns))
        if missing_columns:
            raise ValueError(
                f"Summary CSV is missing columns required for plotting: {missing_columns}"
            )
        make_plot(summary, output_dir / "masking_metrics_lineplot.png")
        print(f"Reused summary: {summary_path}")
        print(f"Saved plot: {output_dir / 'masking_metrics_lineplot.png'}")
        return

    if not input_dir.exists():
        raise FileNotFoundError(input_dir)

    summary_rows = []
    per_gene_tables = []
    for tissue, platform, dataset_dir in discover_dataset_dirs(input_dir):
        for level_dir in sorted(dataset_dir.glob("mask_*pct")):
            match = re.match(r"^mask_(\d+)pct$", level_dir.name)
            if not match:
                continue
            masking_percent = int(match.group(1))
            try:
                true_path, pred_path = find_prediction_pair(level_dir)
            except FileNotFoundError as exc:
                print(f"Warning: skipping incomplete result: {exc}")
                continue
            gene_metrics = calculate_per_gene_metrics(
                true_path,
                pred_path,
                args.recall_threshold,
                args.normalizer,
            )
            gene_metrics.insert(0, "tissue", tissue)
            gene_metrics.insert(1, "platform", platform)
            gene_metrics.insert(2, "masking_percent", masking_percent)
            per_gene_tables.append(gene_metrics)
            summary_rows.append(
                summarize_gene_metrics(
                    gene_metrics,
                    tissue,
                    platform,
                    masking_percent,
                    args.recall_threshold,
                    args.normalizer,
                )
            )

    if not summary_rows:
        raise RuntimeError(f"No masking result folders found below {input_dir}")
    summary = pd.DataFrame(summary_rows).sort_values(["platform", "tissue", "masking_percent"])
    per_gene = pd.concat(per_gene_tables, ignore_index=True)
    average_summary = (
        summary.groupby(["platform", "masking_percent"], as_index=False)[list(METRIC_COLUMNS)]
        .mean(numeric_only=True)
    )
    summary.to_csv(output_dir / "masking_summary_metrics.csv", index=False)
    average_summary.to_csv(output_dir / "masking_average_metrics_by_platform.csv", index=False)
    per_gene.to_csv(output_dir / "masking_per_gene_metrics.csv", index=False)
    (output_dir / "masking_plot_metadata.json").write_text(
        json.dumps(
            {
                "input_dir": str(input_dir),
                "correlation_definition": "mean per-gene Pearson r after retaining the lowest-error 75% of cell pairs",
                "recall_definition": "mean per-gene L1000-style recall: fraction of finite unmatched-gene Pearson correlations below each matched-gene correlation",
                "additional_recall_columns": ["recall_r_gt_0_3", "recall_r_gt_0_5", "recall_r_gt_0_95"],
                "normalized_rmse_definition": f"median per-gene RMSE divided by ground-truth {args.normalizer}",
                "metrics": list(METRIC_COLUMNS),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    make_plot(summary, output_dir / "masking_metrics_lineplot.png")
    print(f"Saved summary: {output_dir / 'masking_summary_metrics.csv'}")
    print(f"Saved per-gene metrics: {output_dir / 'masking_per_gene_metrics.csv'}")
    print(f"Saved plot: {output_dir / 'masking_metrics_lineplot.png'}")


if __name__ == "__main__":
    main()
