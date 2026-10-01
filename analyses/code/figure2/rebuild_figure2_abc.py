#!/usr/bin/env python3
"""Rebuild Figure 2A-C from the prepared, package-local h5ad inputs.

The input roster and transformations follow the manuscript-era R scripts:
counts > 0 define detection; spatial inputs receive the legacy additional
log1p before per-gene mean expression, while scRNA-seq and CosMx values are
used as stored. Prepared h5ad inputs replace the old external GSE paths.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata
import json
from pathlib import Path
import platform
import sys
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
ANALYSES_ROOT = PACKAGE_ROOT / "analyses"
PREPARED_ROOT = PACKAGE_ROOT / "data" / "prepared_tangram"
OUTPUT_ROOT = ANALYSES_ROOT / "outputs" / "figure2abc"


@dataclass(frozen=True)
class SampleSpec:
    key: str
    tissue_label: str
    platform: str
    relative_path: str
    legacy_log1p: bool


# Order is the x-axis order in manuscript Figure 2A.
SAMPLES = (
    SampleSpec("colon_visium", "Colon Visium HD", "Visium HD", "colon_cancer/colon_visium.h5ad", True),
    SampleSpec("lung_visium", "Lung Visium HD", "Visium HD", "lung_normal/lung_visium.h5ad", True),
    SampleSpec("skin_visium", "Skin Visium HD", "Visium HD", "skin_cancer/skin_visium.h5ad", True),
    SampleSpec("breast_visium", "Breast Visium HD", "Visium HD", "breast_cancer/breast_visium.h5ad", True),
    SampleSpec("colon_scrna", "Colon scRNA-seq", "scRNA-seq", "colon_cancer/colon_scrna_tangram_coords.trim_50000_2000.h5ad", False),
    SampleSpec("lung_scrna", "Lung scRNA-seq", "scRNA-seq", "lung_normal/lung_scrna_tangram_coords.trim_50000_2000.h5ad", False),
    SampleSpec("skin_scrna", "Skin scRNA-seq", "scRNA-seq", "skin_cancer/skin_scrna_tangram_coords.trim_50000_2000.h5ad", False),
    SampleSpec("breast_scrna", "Breast scRNA-seq", "scRNA-seq", "breast_cancer/breast_scrna_tangram_coords.trim_50000_2000.h5ad", False),
    SampleSpec("ovary_cosmx", "Ovarian cancer CosMx", "CosMx", "ovarian_cancer/ovarian_scrna_tangram_coords.trim_50000_2000.h5ad", False),
    SampleSpec("colon_xenium", "Colon Xenium", "Xenium", "colon_cancer/colon_xenium.h5ad", True),
    SampleSpec("lung_xenium", "Lung Xenium", "Xenium", "lung_normal/lung_xenium.h5ad", True),
    SampleSpec("skin_xenium", "Skin Xenium", "Xenium", "skin_cancer/skin_xenium.h5ad", True),
    SampleSpec("breast_xenium", "Breast Xenium", "Xenium", "breast_cancer/breast_xenium.h5ad", True),
)
SAMPLE_BY_KEY = {sample.key: sample for sample in SAMPLES}
PLATFORM_ORDER = ("CosMx", "scRNA-seq", "Xenium", "Visium HD")
PLATFORM_COLORS = {
    "CosMx": "#1f77b4",
    "scRNA-seq": "#2ca02c",
    "Xenium": "#ff7f0e",
    "Visium HD": "#ff0e0e",
}


def chunk_sums(matrix: Any, legacy_log1p: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return per-gene expression sums and nonzero-cell counts for one cell block."""
    if sparse.issparse(matrix):
        detected = np.asarray((matrix > 0).sum(axis=0)).ravel().astype(np.int64)
        expression = matrix.astype(np.float64, copy=True)
        if legacy_log1p:
            expression.data = np.log1p(expression.data)
        summed = np.asarray(expression.sum(axis=0)).ravel()
    else:
        dense = np.asarray(matrix)
        detected = np.count_nonzero(dense > 0, axis=0).astype(np.int64)
        expression = dense.astype(np.float64, copy=False)
        if legacy_log1p:
            expression = np.log1p(expression)
        summed = np.sum(expression, axis=0, dtype=np.float64)
    return summed, detected


def cell_detection_counts(matrix: Any) -> np.ndarray:
    """Count expressed genes per cell for one block without densifying sparse data."""
    if sparse.issparse(matrix):
        return np.asarray((matrix > 0).sum(axis=1)).ravel().astype(np.int64)
    return np.count_nonzero(np.asarray(matrix) > 0, axis=1).astype(np.int64)


def nrd0_bandwidth(values: np.ndarray) -> float:
    if hasattr(values, "dataset"):
        values = np.asarray(values.dataset).ravel()
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return 1.0
    standard_deviation = float(np.std(values, ddof=1))
    if standard_deviation <= 0:
        return 1.0
    q25, q75 = np.quantile(values, [0.25, 0.75])
    robust_scale = min(standard_deviation, float((q75 - q25) / 1.34))
    if robust_scale <= 0:
        robust_scale = standard_deviation
    bandwidth = 0.9 * robust_scale * values.size ** (-0.2)
    return bandwidth / standard_deviation


def kde(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Gaussian KDE using R's nrd0 bandwidth rule for comparable density plots."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.zeros_like(grid)
    if values.size == 1 or np.ptp(values) == 0:
        return np.zeros_like(grid)
    from scipy.stats import gaussian_kde

    return gaussian_kde(values, bw_method=nrd0_bandwidth(values))(grid)


def summarize_sample(
    sample: SampleSpec,
    prepared_root: Path,
    seed: int,
    max_cells: int | None,
    chunk_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    path = prepared_root / sample.relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Missing prepared input for {sample.key}: {path}")

    adata = ad.read_h5ad(path, backed="r")
    n_cells, n_genes = adata.shape
    take_n = min(max_cells, n_cells) if max_cells else n_cells
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(n_cells, size=take_n, replace=False)) if take_n < n_cells else np.arange(n_cells)
    selected_mask = np.zeros(n_cells, dtype=bool)
    selected_mask[selected] = True

    cell_counts: list[np.ndarray] = []
    expression_sum = np.zeros(n_genes, dtype=np.float64)
    detected_sum = np.zeros(n_genes, dtype=np.int64)
    processed_cells = 0
    try:
        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            block = adata.X[start:end, :]
            local_selected = selected_mask[start:end]
            if np.any(local_selected):
                detected_per_cell = cell_detection_counts(block)
                cell_counts.append(detected_per_cell[local_selected])

            summed, detected = chunk_sums(block, sample.legacy_log1p)
            expression_sum += summed
            detected_sum += detected
            processed_cells += end - start
    finally:
        adata.file.close()

    cell_detection = np.concatenate(cell_counts) if cell_counts else np.empty(0, dtype=np.int64)
    cell_df = pd.DataFrame({
        "sample": sample.tissue_label,
        "platform": sample.platform,
        "cell_index": selected,
        "detected_genes": cell_detection,
        "log2_detected_genes": np.log2(cell_detection + 1),
    })
    means = expression_sum / processed_cells
    fractions = detected_sum / processed_cells
    gene_names = [str(name) for name in adata.var_names] if hasattr(adata, "var_names") else []
    # Access backed metadata after closing the expression handle is supported by AnnData,
    # but use a stable generic index if a backend does not retain it.
    if len(gene_names) != n_genes:
        gene_names = [f"gene_{i}" for i in range(n_genes)]
    mean_df = pd.DataFrame({
        "sample": sample.tissue_label,
        "platform": sample.platform,
        "gene": gene_names,
        "mean_log1p_expression": means,
    })
    fraction_df = pd.DataFrame({
        "sample": sample.tissue_label,
        "platform": sample.platform,
        "gene": gene_names,
        "detection_fraction": fractions,
    })
    record = {
        **asdict(sample),
        "input": path.relative_to(PACKAGE_ROOT).as_posix() if path.is_relative_to(PACKAGE_ROOT) else str(path),
        "input_size_bytes": path.stat().st_size,
        "n_cells": int(n_cells),
        "n_genes": int(n_genes),
        "cells_processed_for_gene_metrics": int(processed_cells),
        "cells_used_for_panel_a": int(take_n),
    }
    return cell_df, mean_df, fraction_df, record


def plot_panels(cell_data: pd.DataFrame, mean_data: pd.DataFrame, fraction_data: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample_order = [
        sample.tissue_label for sample in SAMPLES
        if (cell_data["sample"] == sample.tissue_label).any()
    ]
    sample_platform = {sample.tissue_label: sample.platform for sample in SAMPLES}

    fig, ax = plt.subplots(figsize=(8.2, 4.3), constrained_layout=True)
    violin_data = [
        cell_data.loc[cell_data["sample"] == label, "log2_detected_genes"].to_numpy()
        for label in sample_order
    ]
    positions = np.arange(1, len(sample_order) + 1, dtype=float)
    violins = ax.violinplot(
        violin_data,
        positions=positions,
        widths=0.85,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method=nrd0_bandwidth,
    )
    for body, label in zip(violins["bodies"], sample_order):
        body.set_facecolor(PLATFORM_COLORS[sample_platform[label]])
        body.set_edgecolor("black")
        body.set_alpha(0.72)
        body.set_linewidth(0.6)
    ax.boxplot(violin_data, positions=positions, widths=0.15, patch_artist=True,
               showfliers=True,
               boxprops={"facecolor": "white", "alpha": 0.7, "linewidth": 0.6},
               medianprops={"color": "black", "linewidth": 0.7},
               whiskerprops={"linewidth": 0.6},
               capprops={"linewidth": 0.6},
               flierprops={"markersize": 1.1, "alpha": 0.35})
    ax.set_xticks(positions, sample_order, rotation=45, ha="right")
    ax.set_ylabel("Genes per cell (log2)")
    ax.set_xlabel("Tissue")
    ax.set_title("Gene detection per cell across platforms")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_dir / "figure2A_gene_detection_per_cell.png", dpi=300)
    fig.savefig(out_dir / "figure2A_gene_detection_per_cell.pdf")
    plt.close(fig)

    for panel, values, value_column, xlabel, xlim in (
        ("B", mean_data, "mean_log1p_expression", "Avg. log1p exp per gene", (0, 1.5)),
        ("C", fraction_data, "detection_fraction", "Expressing cells frac.", (0, 0.6)),
    ):
        fig, ax = plt.subplots(figsize=(4.1, 3.8), constrained_layout=True)
        grid = np.linspace(*xlim, 512)
        for platform in PLATFORM_ORDER:
            group = values.loc[values["platform"] == platform, value_column].to_numpy()
            if panel == "B":
                group = group[group > 0.1]
            if group.size == 0:
                continue
            ax.plot(grid, kde(group, grid), color=PLATFORM_COLORS[platform], linewidth=1.2, label=platform)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.set_title("Expression profile" if panel == "B" else "Detect fraction")
        ax.spines[["top", "right"]].set_visible(False)
        if panel == "C":
            ax.legend(title="Platform", frameon=False, loc="center left", bbox_to_anchor=(0.98, 0.5))
        fig.savefig(out_dir / f"figure2{panel}_platform_density.png", dpi=300, bbox_inches="tight")
        fig.savefig(out_dir / f"figure2{panel}_platform_density.pdf", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, default=PREPARED_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--max-cells", type=int, default=None,
                        help="Limit only the random cell sample in panel A; panels B-C still summarize all cells.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--samples", nargs="*", choices=tuple(SAMPLE_BY_KEY), default=None,
                        help="Optional sample keys for a smoke run; omit to process the full Figure 2A-C roster.")
    args = parser.parse_args()
    if args.chunk_size < 1 or (args.max_cells is not None and args.max_cells < 1):
        parser.error("--chunk-size and --max-cells must be positive")

    selected_samples = [SAMPLE_BY_KEY[key] for key in args.samples] if args.samples else list(SAMPLES)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_cells: list[pd.DataFrame] = []
    all_means: list[pd.DataFrame] = []
    all_fractions: list[pd.DataFrame] = []
    input_records = []
    for sample in selected_samples:
        print(f"Processing {sample.tissue_label}: {sample.relative_path}", flush=True)
        cell_df, mean_df, fraction_df, record = summarize_sample(
            sample, args.prepared_root, args.seed, args.max_cells, args.chunk_size
        )
        all_cells.append(cell_df)
        all_means.append(mean_df)
        all_fractions.append(fraction_df)
        input_records.append(record)
        print(f"  cells={record['n_cells']:,}; genes={record['n_genes']:,}; A cells={record['cells_used_for_panel_a']:,}", flush=True)

    cells = pd.concat(all_cells, ignore_index=True)
    means = pd.concat(all_means, ignore_index=True)
    fractions = pd.concat(all_fractions, ignore_index=True)
    cells.to_csv(args.output_dir / "figure2A_gene_detection_per_cell.csv", index=False)
    means.to_csv(args.output_dir / "figure2B_mean_log1p_expression_per_gene.csv", index=False)
    fractions.to_csv(args.output_dir / "figure2C_detection_fraction_per_gene.csv", index=False)
    plot_panels(cells, means, fractions, args.output_dir)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "package_versions": {
            package: metadata.version(package)
            for package in ("anndata", "matplotlib", "numpy", "pandas", "scipy")
        },
        "seed": args.seed,
        "chunk_size": args.chunk_size,
        "panel_a_sample_cap_per_dataset": args.max_cells,
        "scope": "full-roster" if args.samples is None and args.max_cells is None else "subset-or-smoke-run",
        "transform_note": "Figure 2B follows legacy Gene_expr_distro.R: apply log1p to the prepared spatial h5ad X values; use scRNA-seq and CosMx X as stored.",
        "inputs": input_records,
        "outputs": [
            "figure2A_gene_detection_per_cell.csv",
            "figure2B_mean_log1p_expression_per_gene.csv",
            "figure2C_detection_fraction_per_gene.csv",
            "figure2A_gene_detection_per_cell.png",
            "figure2A_gene_detection_per_cell.pdf",
            "figure2B_platform_density.png",
            "figure2B_platform_density.pdf",
            "figure2C_platform_density.png",
            "figure2C_platform_density.pdf",
        ],
    }
    (args.output_dir / "figure2abc_run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Figure 2A-C outputs under {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
