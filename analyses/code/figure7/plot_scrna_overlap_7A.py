#!/usr/bin/env python3
"""Plot scRNA-seq support for newly detected spatial marker genes."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS = PACKAGE_ROOT / "analyses" / "outputs" / "figure7" / "figure7a"
DEFAULT_OUTPUT = PACKAGE_ROOT / "analyses" / "outputs" / "figure7" / "plots"

TISSUE_ORDER = ["skin_melanoma", "ovarian_cancer", "colorectal_cancer"]
TISSUE_LABELS = {
    "skin_melanoma": "Skin cancer",
    "ovarian_cancer": "Ovarian cancer",
    "colorectal_cancer": "Colon cancer",
}
EXCLUDE_7A = {"Non-malignant", "Unresolved", "Unknown"}
ALIASES = {
    ("ovarian_cancer", "B-cells"): "B cell",
    ("ovarian_cancer", "Mast-cells"): "Mast cells",
    ("ovarian_cancer", "T-cells"): "T cell",
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf"), default=["png", "pdf"])
    args = parser.parse_args(argv)
    results_dir = args.results_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    summary_path = results_dir / "overlap_by_cell_type_all_tissues.csv"
    enrichment_path = results_dir / "scrna_marker_overlap_enrichment.csv"
    for path in (summary_path, enrichment_path, HERE / "marker_gene_celltype_increase.csv"):
        if not path.is_file():
            raise FileNotFoundError(f"Figure 7A plot input not found: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(summary_path)
    enrichment = pd.read_csv(enrichment_path)
    data = summary.merge(
        enrichment[["tissue", "cell_type", "new_markers_testable", "q_global"]],
        on=["tissue", "cell_type"],
        how="left",
        validate="one_to_one",
    )
    # Reuse Figure 7A's rank to order cell types, but keep each tissue/cell-type
    # pair distinct. The main Figure 7A CSV pools Seurat marker counts by label;
    # it must not be used as the count source for these tissue-specific rows.
    counts_7a = pd.read_csv(HERE / "marker_gene_celltype_increase.csv")
    ranked_labels = [
        label for label in counts_7a.sort_values("combined_genes", ascending=False)
        .head(40)["cluster"].astype(str)
        if label not in EXCLUDE_7A
    ]
    label_rank = {label: rank for rank, label in enumerate(ranked_labels)}

    # Keep tissue-specific rows throughout, including zero-imputed cases.
    data["plot_cell_type"] = [
        ALIASES.get((tissue, label), label)
        for tissue, label in zip(data["tissue"], data["cell_type"])
    ]
    data = data[data["plot_cell_type"].isin(label_rank)].copy()
    for col in [
        "n_original_spatial_markers",
        "n_imputed_spatial_markers",
        "n_new_spatial_markers",
        "n_new_markers_overlapping_scRNA",
    ]:
        data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0).astype(int)
    data["new_markers_testable"] = data["new_markers_testable"].fillna(0).astype(int)
    data["overlap"] = data["n_new_markers_overlapping_scRNA"].astype(int)
    data["overlap_pct"] = np.where(
        data["new_markers_testable"] > 0,
        100 * data["overlap"] / data["new_markers_testable"],
        np.nan,
    )
    data["q_global"] = pd.to_numeric(data["q_global"], errors="coerce")

    inconsistent_zero_counts = data[
        (data["n_imputed_spatial_markers"] == 0)
        & (
            (data["n_new_spatial_markers"] > 0)
            | (data["n_new_markers_overlapping_scRNA"] > 0)
        )
    ]
    if not inconsistent_zero_counts.empty:
        raise ValueError(
            "A cell type has scRNA-supported new markers despite zero imputed markers:\n"
            f"{inconsistent_zero_counts[['tissue', 'cell_type', 'n_imputed_spatial_markers', 'n_new_spatial_markers', 'n_new_markers_overlapping_scRNA']]}"
        )

    # A displayed x-axis category is a tissue-qualified cell type. This avoids
    # collisions such as skin Macrophage vs. colorectal Macrophages and makes
    # each count column refer to the same tissue as its overlap/enrichment cell.
    data = data[
        (data["n_original_spatial_markers"] > 0)
        | (data["n_imputed_spatial_markers"] > 0)
    ].copy()
    duplicate_pairs = data.duplicated(["tissue", "plot_cell_type"], keep=False)
    if duplicate_pairs.any():
        duplicates = data.loc[duplicate_pairs, ["tissue", "cell_type", "plot_cell_type"]]
        raise ValueError(f"Cell-type aliases are not unique within tissue:\n{duplicates}")

    tissue_rank = {label: rank for rank, label in enumerate(TISSUE_ORDER)}
    data["_tissue_rank"] = data["tissue"].map(tissue_rank)
    data["_label_rank"] = data["plot_cell_type"].map(label_rank)
    data = data.sort_values(["_tissue_rank", "_label_rank"])
    categories = list(zip(data["tissue"], data["plot_cell_type"]))
    pair_rows = {
        (row.tissue, row.plot_cell_type): row
        for row in data.itertuples(index=False)
    }
    original_marker_counts = np.array(
        [pair_rows[pair].n_original_spatial_markers for pair in categories], dtype=float
    )
    imputed_marker_counts = np.array(
        [pair_rows[pair].n_imputed_spatial_markers for pair in categories], dtype=float
    )
    marker_count_max = max(1, int(np.nanmax([original_marker_counts, imputed_marker_counts])))
    categories = list(dict.fromkeys(categories))
    category_lookup = {pair: i for i, pair in enumerate(categories)}
    data = data[data["n_new_spatial_markers"] > 0].copy()

    pct_grid = np.full((len(TISSUE_ORDER), len(categories)), np.nan)
    q_grid = np.full_like(pct_grid, np.nan)
    tissue_lookup = {label: i for i, label in enumerate(TISSUE_ORDER)}
    for _, row in data.iterrows():
        x = category_lookup.get((row["tissue"], row["plot_cell_type"]))
        y = tissue_lookup.get(row["tissue"])
        if x is None or y is None:
            continue
        pct_grid[y, x] = row["overlap_pct"]
        q_grid[y, x] = row["q_global"]

    # Use the requested significance threshold rather than a broad q-value
    # gradient. Status 0 = tested, not significant; 1 = q < 0.05; 2 = not tested.
    q_status = np.full(q_grid.shape, 2, dtype=int)
    tested = np.isfinite(q_grid)
    q_status[tested] = (q_grid[tested] < 0.05).astype(int)
    n_tested_by_tissue = tested.sum(axis=1)
    n_significant_by_tissue = (q_grid < 0.05).sum(axis=1)

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(12.5, 4.0))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.22)
    ax_inc = fig.add_subplot(grid[0])
    ax_overlap = fig.add_subplot(grid[1], sharex=ax_inc)

    # Two aligned raw-count rows replace the old bar plot and show the baseline
    # next to imputed results without exaggerating percentage changes.
    count_matrix = np.ma.masked_invalid(np.vstack([original_marker_counts, imputed_marker_counts]))
    count_cmap = plt.get_cmap("YlGnBu").copy()
    count_cmap.set_bad("#eeeeee")
    count_image = ax_inc.imshow(count_matrix, aspect="auto", cmap=count_cmap, vmin=0, vmax=marker_count_max, interpolation="none")
    ax_inc.set_yticks([0, 1])
    ax_inc.set_yticklabels(["Original markers", "Imputed markers"], fontsize=9.0)
    ax_inc.set_title("Tissue-specific marker counts by cell type", loc="left", fontsize=9.0, pad=3)
    ax_inc.tick_params(axis="x", bottom=False, labelbottom=False, length=0)
    ax_inc.tick_params(axis="y", length=0, pad=5)
    ax_inc.set_ylim(1.5, -0.5)
    ax_inc.set_xlim(-0.5, len(categories) - 0.5)
    ax_inc.set_xticks(np.arange(-0.5, len(categories), 1), minor=True)
    ax_inc.set_yticks([-0.5, 0.5, 1.5], minor=True)
    ax_inc.grid(which="minor", color="white", linewidth=0.8)
    ax_inc.tick_params(which="minor", bottom=False, left=False)
    for spine in ax_inc.spines.values():
        spine.set_visible(False)
    for y, row in enumerate([original_marker_counts, imputed_marker_counts]):
        for x, value in enumerate(row):
            if np.isfinite(value):
                ink = "white" if value >= 0.62 * marker_count_max else "#262626"
                ax_inc.text(x, y, f"{value:.0f}", ha="center", va="center", fontsize=7.0, color=ink)
            else:
                ax_inc.text(x, y, "NA", ha="center", va="center", fontsize=6.8, color="#555555")

    # Three tissue-specific overlap rows, aligned to the same cell-type axis.
    from matplotlib.colors import BoundaryNorm, ListedColormap

    overlap_cmap = ListedColormap(["#e3e8ed", "#b23a48", "#eeeeee"])
    overlap_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], overlap_cmap.N)
    overlap_image = ax_overlap.imshow(q_status, aspect="auto", cmap=overlap_cmap, norm=overlap_norm, interpolation="none")
    ax_overlap.set_yticks(np.arange(len(TISSUE_ORDER)))
    tissue_ticks = [
        f"{TISSUE_LABELS[t]} ({n_significant_by_tissue[i]}/{n_tested_by_tissue[i]})"
        for i, t in enumerate(TISSUE_ORDER)
    ]
    ax_overlap.set_yticklabels(tissue_ticks, fontsize=8.2)
    ax_overlap.set_xticks(np.arange(len(categories)))
    x_labels = [f"{TISSUE_LABELS[tissue]}: {cell_type}" for tissue, cell_type in categories]
    ax_overlap.set_xticklabels(x_labels, rotation=50, ha="right", rotation_mode="anchor", fontsize=7.2)
    ax_overlap.tick_params(axis="y", length=0, pad=10)
    ax_overlap.tick_params(axis="x", length=0, pad=2)
    ax_overlap.set_xlim(-0.5, len(categories) - 0.5)
    ax_overlap.set_ylim(len(TISSUE_ORDER) - 0.5, -0.5)
    ax_overlap.set_title("New markers overlapping scRNA-seq (%)", loc="left", fontsize=9.0, pad=3)
    ax_overlap.set_xticks(np.arange(-0.5, len(categories), 1), minor=True)
    ax_overlap.set_yticks(np.arange(-0.5, len(TISSUE_ORDER), 1), minor=True)
    ax_overlap.grid(which="minor", color="white", linewidth=0.8)
    ax_overlap.tick_params(which="minor", bottom=False, left=False)
    for spine in ax_overlap.spines.values():
        spine.set_visible(False)

    # Mark transitions between tissue groups on both aligned heatmaps.
    tissue_sizes = [sum(tissue == t for tissue, _ in categories) for t in TISSUE_ORDER]
    boundary = 0
    for size in tissue_sizes[:-1]:
        boundary += size
        if boundary:
            for axis in (ax_inc, ax_overlap):
                axis.axvline(boundary - 0.5, color="#777777", linewidth=0.8, zorder=4)
    for y in range(len(TISSUE_ORDER)):
        for x in range(len(categories)):
            pct = pct_grid[y, x]
            if np.isfinite(pct):
                text_color = "white" if q_status[y, x] == 1 else "#262626"
                ax_overlap.text(x, y, f"{pct:.0f}", ha="center", va="center", fontsize=7.0, color=text_color)

    # Dedicated right-side axes keep both heatmaps' cell centers aligned.
    fig.subplots_adjust(left=0.075, right=0.865, top=0.96, bottom=0.46)
    fig.canvas.draw()
    inc_pos = ax_inc.get_position()
    overlap_pos = ax_overlap.get_position()
    # Stack both scales in one right-hand column; each bar spans only the rows
    # whose colors it explains.
    count_cax = fig.add_axes([0.89, inc_pos.y0, 0.012, inc_pos.height])
    q_cax = fig.add_axes([0.89, overlap_pos.y0, 0.012, overlap_pos.height])
    inc_bar = fig.colorbar(count_image, cax=count_cax)
    inc_bar.set_label("Marker count", fontsize=8.0, labelpad=3)
    inc_bar.set_ticks(np.linspace(0, marker_count_max, 3, dtype=int))
    inc_bar.ax.tick_params(labelsize=7.0, length=1.5, pad=1)
    q_bar = fig.colorbar(overlap_image, cax=q_cax, boundaries=[-0.5, 0.5, 1.5, 2.5], ticks=[0, 1, 2])
    q_bar.set_label("Enrichment", fontsize=8.0, labelpad=3)
    q_bar.set_ticklabels(["q ≥ 0.05", "q < 0.05", "NA"])
    q_bar.ax.tick_params(labelsize=6.8, length=1.5, pad=1)
    outputs = []
    if "png" in args.formats:
        png_path = output_dir / "figure7a_marker_increase_scrna_overlap_heatmap_rank_auc.png"
        fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
        outputs.append(png_path)
    if "pdf" in args.formats:
        pdf_path = output_dir / "figure7a_marker_increase_scrna_overlap_heatmap_rank_auc.pdf"
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        outputs.append(pdf_path)
    plt.close(fig)
    for path in outputs:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
