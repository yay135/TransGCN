#!/usr/bin/env python3
"""Plot recovery of scRNA-seq-enriched GO terms by original/imputed Xenium."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS = PACKAGE_ROOT / "analyses" / "outputs" / "figure7" / "figure7b"
DEFAULT_OUTPUT = PACKAGE_ROOT / "analyses" / "outputs" / "figure7" / "plots"

TISSUES = ["skin_melanoma", "ovarian_cancer", "colorectal_cancer"]
TISSUE_LABELS = {
    "skin_melanoma": "Skin cancer",
    "ovarian_cancer": "Ovarian cancer",
    "colorectal_cancer": "Colon cancer",
}
ONTOLOGIES = ["BP", "CC", "MF"]
ONTOLOGY_LABELS = {
    "BP": "Biological Process",
    "CC": "Cellular Component",
    "MF": "Molecular Function",
}
SOURCE_ORDER = ["Original_Xenium", "Imputed_Xenium"]
SOURCE_LABELS = {"Original_Xenium": "Original Xenium", "Imputed_Xenium": "Imputed Xenium"}
COLORS = {"Original_Xenium": "#486581", "Imputed_Xenium": "#C44E52"}


def paired_bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile interval for a sample mean; returns NaNs for no observations."""
    if values.size == 0:
        return np.nan, np.nan
    samples = rng.choice(values, size=(5000, values.size), replace=True).mean(axis=1)
    return tuple(np.quantile(samples, [0.025, 0.975]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf"), default=["png", "pdf"])
    args = parser.parse_args(argv)
    results_dir = args.results_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    input_path = results_dir / "go_term_recovery_vs_scrna.csv"
    if not input_path.is_file():
        raise FileNotFoundError(f"GO comparison results not found: {input_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(input_path)
    required = {
        "tissue", "cell_type", "ontology", "spatial_source", "scRNA_term_recall"
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing columns in {input_path.name}: {sorted(missing)}")

    wide = data.pivot_table(
        index=["tissue", "cell_type", "ontology"],
        columns="spatial_source",
        values="scRNA_term_recall",
        aggfunc="first",
    ).reset_index()
    for source in SOURCE_ORDER:
        if source not in wide:
            wide[source] = np.nan
    # Only compare cell types with a scRNA-seq enriched-term reference and a
    # computed result for both Xenium sources.
    paired = wide.dropna(subset=SOURCE_ORDER).copy()
    if paired.empty:
        raise ValueError("No paired original/imputed GO-term recall values found.")

    paired["Original_Xenium"] = pd.to_numeric(paired["Original_Xenium"], errors="coerce")
    paired["Imputed_Xenium"] = pd.to_numeric(paired["Imputed_Xenium"], errors="coerce")
    paired = paired.dropna(subset=SOURCE_ORDER)
    paired["delta"] = paired["Imputed_Xenium"] - paired["Original_Xenium"]

    rows = []
    for (tissue, ontology), group in paired.groupby(["tissue", "ontology"], sort=False):
        if tissue not in TISSUES or ontology not in ONTOLOGIES:
            continue
        rows.append(
            {
                "tissue": tissue,
                "ontology": ontology,
                "n_cell_types": len(group),
                "original_mean_recall_pct": 100 * group["Original_Xenium"].mean(),
                "imputed_mean_recall_pct": 100 * group["Imputed_Xenium"].mean(),
                "mean_change_percentage_points": 100 * group["delta"].mean(),
                "median_change_percentage_points": 100 * group["delta"].median(),
                "cell_types_improved": int((group["delta"] > 0).sum()),
                "cell_types_unchanged": int((group["delta"] == 0).sum()),
                "cell_types_decreased": int((group["delta"] < 0).sum()),
            }
        )
    summary = pd.DataFrame(rows)
    summary_path = output_dir / "go_term_recovery_plot_summary.csv"
    summary.to_csv(summary_path, index=False)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        nrows=len(TISSUES),
        ncols=len(ONTOLOGIES),
        figsize=(12.0, 4.0),
        sharey=True,
        squeeze=False,
    )
    rng = np.random.default_rng(7)

    for row_i, tissue in enumerate(TISSUES):
        for col_i, ontology in enumerate(ONTOLOGIES):
            ax = axes[row_i, col_i]
            group = paired[(paired["tissue"] == tissue) & (paired["ontology"] == ontology)]
            n = len(group)
            if n:
                original = group["Original_Xenium"].to_numpy(dtype=float)
                imputed = group["Imputed_Xenium"].to_numpy(dtype=float)
                jitter = rng.uniform(-0.055, 0.055, size=n)
                for k in range(n):
                    ax.plot(
                        [0 + jitter[k], 1 + jitter[k]],
                        [100 * original[k], 100 * imputed[k]],
                        color="#9AA5B1",
                        linewidth=0.65,
                        alpha=0.45,
                        zorder=1,
                    )

                for x, source, values in (
                    (0, "Original_Xenium", original),
                    (1, "Imputed_Xenium", imputed),
                ):
                    x_values = x + jitter
                    ax.scatter(
                        x_values,
                        100 * values,
                        s=15,
                        color=COLORS[source],
                        alpha=0.68,
                        edgecolors="white",
                        linewidths=0.25,
                        zorder=2,
                    )
                    mean = float(np.mean(values))
                    low, high = paired_bootstrap_ci(values, rng)
                    ax.errorbar(
                        x,
                        100 * mean,
                        yerr=[[100 * (mean - low)], [100 * (high - mean)]],
                        fmt="D",
                        markersize=4.0,
                        color=COLORS[source],
                        ecolor=COLORS[source],
                        elinewidth=1.25,
                        capsize=2.2,
                        markeredgecolor="white",
                        markeredgewidth=0.45,
                        zorder=4,
                    )
                mean_delta = 100 * float(group["delta"].mean())
                improved = int((group["delta"] > 0).sum())
                ax.text(
                    0.5,
                    0.97,
                    f"n={n}; mean Δ {mean_delta:+.1f} pp\n{improved}/{n} cell types improved",
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=8.2,
                    color="#333333",
                )
            else:
                ax.text(0.5, 0.5, "No paired terms", transform=ax.transAxes, ha="center", va="center")

            if row_i == 0:
                ax.set_title(ONTOLOGY_LABELS[ontology], pad=3)
            ax.set_xticks([0, 1], ["Original", "Imputed"])
            ax.set_xlim(-0.32, 1.32)
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis="y", color="#D9E0E6", linewidth=0.55, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_ylabel("")
            if col_i == 0:
                ax.text(
                    -0.22,
                    0.5,
                    TISSUE_LABELS[tissue],
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    clip_on=False,
                )

    fig.suptitle(
        "Imputed Xenium recovers scRNA-seq-enriched GO terms",
        fontsize=14,
        y=0.975,
    )
    fig.supylabel("GO-term recall (%)", x=0.018, fontsize=12)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.87, bottom=0.13, hspace=0.46, wspace=0.18)
    # Match the original Figure 7B canvas (12 × 4 inches; 3600 × 1200 px at 300 dpi).
    outputs = []
    if "png" in args.formats:
        png_path = output_dir / "figure7b_go_term_recovery_rank_auc.png"
        fig.savefig(png_path, dpi=300, facecolor="white")
        outputs.append(png_path)
    if "pdf" in args.formats:
        pdf_path = output_dir / "figure7b_go_term_recovery_rank_auc.pdf"
        fig.savefig(pdf_path, facecolor="white")
        outputs.append(pdf_path)
    plt.close(fig)

    for path in outputs:
        print(f"Saved {path}")
    print(f"Saved {summary_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
