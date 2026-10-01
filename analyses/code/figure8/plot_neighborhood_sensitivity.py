#!/usr/bin/env python3
"""Plot neighborhood-size sensitivity from existing TransGCN metric summaries.

This script reuses each run's ``neighborhood_summary.csv``; it does not read
prediction matrices or rerun inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


METRICS = {
    "per_gene_correlation": "Mean gene Pearson r",
    "normalized_rmse": "Median normalized RMSE",
    "per_gene_recall": "Mean L1000-style recall",
}
MARKERS = {
    "per_gene_correlation": "o",
    "normalized_rmse": "^",
    "per_gene_recall": "s",
}
REQUIRED_COLUMNS = {"tissue", "platform", "neighborhood_size", *METRICS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input_dir",
        default="neighborhood_sensitivity_results",
        help="Root directory containing per-dataset neighborhood_summary.csv files.",
    )
    parser.add_argument(
        "--output_dir",
        default="neighborhood_sensitivity_plots",
        help="Directory for the combined summary and figure.",
    )
    parser.add_argument(
        "--summary_csv",
        default=None,
        help="Reuse a combined summary CSV and redraw the figure only.",
    )
    return parser.parse_args()


def load_summary(input_dir: Path) -> pd.DataFrame:
    files = sorted(input_dir.rglob("neighborhood_summary.csv"))
    if not files:
        raise FileNotFoundError(f"No neighborhood_summary.csv files found under {input_dir}")

    frames = []
    for path in files:
        frame = pd.read_csv(path)
        missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        frames.append(frame)

    summary = pd.concat(frames, ignore_index=True)
    summary["neighborhood_size"] = pd.to_numeric(summary["neighborhood_size"], errors="coerce")
    for metric in METRICS:
        summary[metric] = pd.to_numeric(summary[metric], errors="coerce")
    summary = summary.dropna(subset=["tissue", "platform", "neighborhood_size"])
    summary = summary.drop_duplicates(
        subset=["tissue", "platform", "neighborhood_size"], keep="last"
    )
    if summary.empty:
        raise ValueError(f"No usable metric rows found in summaries under {input_dir}")
    return summary.sort_values(["platform", "tissue", "neighborhood_size"])


def make_plot(summary: pd.DataFrame, output_path: Path) -> None:
    title_size = 12
    axis_label_size = 9
    tick_label_size = 8
    legend_text_size = 7.5

    platform_order = ["Xenium", "Visium HD"]
    platforms = [p for p in platform_order if p in set(summary["platform"])]
    platforms.extend(sorted(set(summary["platform"]) - set(platforms)))
    tissues = list(dict.fromkeys(summary["tissue"].tolist()))
    palette = plt.get_cmap("tab10").colors
    colors = {tissue: palette[i % len(palette)] for i, tissue in enumerate(tissues)}

    fig, axes = plt.subplots(1, len(platforms), figsize=(7, 5), squeeze=False)
    axes = axes[0]
    for panel_index, (ax, platform) in enumerate(zip(axes, platforms)):
        platform_df = summary[summary["platform"] == platform]
        for tissue in tissues:
            tissue_df = platform_df[platform_df["tissue"] == tissue].sort_values(
                "neighborhood_size"
            )
            if tissue_df.empty:
                continue
            for metric in METRICS:
                ax.plot(
                    tissue_df["neighborhood_size"],
                    tissue_df[metric],
                    color=colors[tissue],
                    marker=MARKERS[metric],
                    linewidth=1.35,
                    markersize=5,
                )

        mean_df = platform_df.groupby("neighborhood_size", as_index=False)[
            list(METRICS)
        ].mean(numeric_only=True)
        for metric in METRICS:
            ax.plot(
                mean_df["neighborhood_size"],
                mean_df[metric],
                color="black",
                linestyle="--",
                marker=MARKERS[metric],
                linewidth=2,
                markersize=6,
                markerfacecolor="white",
                markeredgecolor="black",
            )

        ax.set_title(platform, fontsize=title_size)
        ax.set_xlabel("Neighborhood size (cells)", fontsize=axis_label_size)
        ax.set_xticks(sorted(platform_df["neighborhood_size"].unique()))
        ax.tick_params(axis="both", labelsize=tick_label_size)
        ax.grid(True, alpha=0.25)
        if panel_index == 0:
            ax.set_ylabel("Metric value", fontsize=axis_label_size)

    tissue_handles = [
        Line2D([0], [0], color=colors[tissue], lw=2, label=tissue)
        for tissue in tissues
    ]
    metric_handles = [
        Line2D([0], [0], color="black", marker=MARKERS[metric], lw=1.4, label=label)
        for metric, label in METRICS.items()
    ]
    mean_handle = Line2D(
        [0], [0], color="black", linestyle="--", linewidth=2, label="Mean across tissues"
    )
    fig.legend(
        handles=tissue_handles + metric_handles + [mean_handle],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        frameon=False,
        prop={"size": legend_text_size},
    )
    fig.suptitle("TransGCN neighborhood-size sensitivity", y=0.96, fontsize=title_size)
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.28, top=0.87, wspace=0.12)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.summary_csv:
        summary_path = Path(args.summary_csv).resolve()
        if not summary_path.is_file():
            raise FileNotFoundError(f"Summary CSV not found: {summary_path}")
        summary = pd.read_csv(summary_path)
        missing = sorted(REQUIRED_COLUMNS - set(summary.columns))
        if missing:
            raise ValueError(f"{summary_path} is missing required columns: {missing}")
    else:
        input_dir = Path(args.input_dir).resolve()
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        summary = load_summary(input_dir)
        summary.to_csv(output_dir / "neighborhood_sensitivity_summary_metrics.csv", index=False)

    plot_path = output_dir / "neighborhood_sensitivity_lineplot.png"
    make_plot(summary, plot_path)
    (output_dir / "neighborhood_sensitivity_plot_metadata.json").write_text(
        json.dumps(
            {
                "summary_source": str(Path(args.summary_csv).resolve())
                if args.summary_csv
                else str(Path(args.input_dir).resolve()),
                "metrics": list(METRICS),
                "average_line": "mean across tissues, calculated separately within each platform and neighborhood size",
                "plot_width_inches": 7,
                "plot_dpi": 300,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    main()
