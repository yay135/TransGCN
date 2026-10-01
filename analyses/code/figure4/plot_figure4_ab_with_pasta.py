"""Create stacked, labeled Figure 4A-B cell-level cosine-similarity maps.

The script uses the existing masked-expression CSV outputs for the skin-cancer
Xenium and colon-cancer Visium HD examples. It includes PASTA and writes one
composite PNG and PDF with a common 0-1 cosine-similarity scale. Because the
current exports do not share gene identities across all methods, each tissue
uses the same number of genes for every method. Each cell's plotted score is
the median across 20 random gene subsets.

Run from any directory, for example:
    python plot_figure4_ab_with_pasta.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


# The upload keeps the tissue folders at the repository root.
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class MethodSpec:
    label: str
    result_dir: Path


@dataclass(frozen=True)
class TissueSpec:
    panel: str
    label: str
    reference_h5ad: Path
    methods: tuple[MethodSpec, ...]


METHOD_ORDER = ("SpaGE", "Seurat", "Tangram", "PASTA", "stPlus", "GraphST", "TransGCN")
MAX_CELLS = 10_000
GENE_SUBSET_REPLICATES = 20
GENE_SUBSET_SEED = 20260913


def tissue_specs() -> tuple[TissueSpec, TissueSpec]:
    """Return the two Figure 4 example tissues and their result directories."""

    skin = ROOT / "skin cancer"
    colon = ROOT / "colon cancer"

    return (
        TissueSpec(
            panel="A",
            label="Skin cancer\n(Xenium)",
            reference_h5ad=skin / "Xenium" / "Xenium_V1_hSkin_Melanoma_Base_FFPE_outs.h5ad",
            methods=(
                MethodSpec("SpaGE", skin / "results_spage_mnn"),
                MethodSpec("Seurat", skin / "results_seurat"),
                MethodSpec("Tangram", skin / "results_tangram"),
                MethodSpec("PASTA", skin / "results_pasta"),
                MethodSpec("stPlus", skin / "results_stplus"),
                MethodSpec("GraphST", skin / "results_graphst"),
                MethodSpec(
                    "TransGCN",
                    skin / "benchmark_20260901080430_skin_bat_transgcn_edges_c1e7b1dc",
                ),
            ),
        ),
        TissueSpec(
            panel="B",
            label="Colon cancer\n(Visium HD)",
            reference_h5ad=colon / "prepared_tangram" / "colon_visium.h5ad",
            methods=(
                MethodSpec("SpaGE", colon / "results_visium_spage_mnn"),
                MethodSpec("Seurat", colon / "results_visium_seurat"),
                MethodSpec("Tangram", colon / "results_visium_tangram"),
                MethodSpec("PASTA", colon / "results_visium_pasta"),
                MethodSpec("stPlus", colon / "results_visium_stplus"),
                MethodSpec("GraphST", colon / "results_visium_graphst"),
                MethodSpec(
                    "TransGCN",
                    colon / "benchmark_20260902011026_colon_visium_simspot_transgcn_edges_c1e7b1dc",
                ),
            ),
        ),
    )


def find_single_file(result_dir: Path, prefix: str) -> Path:
    files = sorted(result_dir.glob(f"{prefix}*.csv"))
    if not files:
        raise FileNotFoundError(f"No {prefix}*.csv file found in {result_dir}")
    if len(files) > 1:
        preferred = [f for f in files if "pathway" not in f.name.lower()]
        if len(preferred) == 1:
            return preferred[0]
        raise RuntimeError(f"Multiple candidate {prefix} files found in {result_dir}: {files}")
    return files[0]


def csv_cell_ids(csv_path: Path) -> tuple[str, np.ndarray]:
    header = pd.read_csv(csv_path, nrows=0)
    id_col = str(header.columns[0])
    ids = pd.read_csv(csv_path, usecols=[id_col], dtype={id_col: str})[id_col].to_numpy()
    return id_col, ids


def method_shared_genes(method: MethodSpec) -> tuple[str, ...]:
    """Return genes present in both the true and predicted CSV for one method."""

    true_path = find_single_file(method.result_dir, "X_true")
    pred_path = find_single_file(method.result_dir, "X_pred")
    true_header = pd.read_csv(true_path, nrows=0)
    pred_genes = set(map(str, pd.read_csv(pred_path, nrows=0).columns[1:]))
    return tuple(str(g) for g in true_header.columns[1:] if str(g) in pred_genes)


def tissue_equal_gene_sets(tissue: TissueSpec) -> tuple[dict[str, tuple[str, ...]], int]:
    """Select the same number of genes for every model within one tissue.

    Gene identities can differ between the exported model files. The target
    count is therefore the smallest true/predicted overlap across methods.
    """

    per_method = {method.label: method_shared_genes(method) for method in tissue.methods}
    target_count = min(len(genes) for genes in per_method.values())
    if target_count == 0:
        counts = ", ".join(f"{label}={len(genes)}" for label, genes in per_method.items())
        raise RuntimeError(f"No usable genes for {tissue.label}: {counts}")

    rng = np.random.default_rng(0)
    selected: dict[str, tuple[str, ...]] = {}
    for label, genes in per_method.items():
        if len(genes) == target_count:
            selected[label] = genes
        else:
            indices = np.sort(rng.choice(len(genes), size=target_count, replace=False))
            selected[label] = tuple(genes[index] for index in indices)
    return selected, target_count


def paired_cell_ids(reference_h5ad: Path, method: MethodSpec) -> tuple[str, ...]:
    """Find cells shared by the reference, true CSV, and predicted CSV."""

    true_path = find_single_file(method.result_dir, "X_true")
    pred_path = find_single_file(method.result_dir, "X_pred")
    true_id_col, true_ids = csv_cell_ids(true_path)
    pred_id_col, pred_ids = csv_cell_ids(pred_path)
    if true_id_col != pred_id_col:
        raise ValueError(f"ID columns differ for {method.label}: {true_id_col!r} vs {pred_id_col!r}")

    reference = ad.read_h5ad(reference_h5ad, backed="r")
    reference_ids = set(map(str, reference.obs_names))
    pred_id_set = set(pred_ids)
    ids = tuple(cell for cell in true_ids if cell in pred_id_set and cell in reference_ids)
    if not ids:
        raise ValueError(f"No common reference/true/predicted cells for {method.label} in {method.result_dir}")
    if len(ids) <= MAX_CELLS:
        return ids
    rng = np.random.default_rng(0)
    keep = np.sort(rng.choice(len(ids), size=MAX_CELLS, replace=False))
    return tuple(ids[index] for index in keep)


def read_expression_pair(
    true_path: Path,
    pred_path: Path,
    selected_cells: Iterable[str],
    genes: Iterable[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Read aligned true/predicted matrices for a selected cell set."""

    true_header = pd.read_csv(true_path, nrows=0)
    pred_header = pd.read_csv(pred_path, nrows=0)
    true_id_col = str(true_header.columns[0])
    pred_id_col = str(pred_header.columns[0])
    if true_id_col != pred_id_col:
        raise ValueError(f"ID columns differ: {true_id_col!r} vs {pred_id_col!r}")

    available_genes = [
        str(g)
        for g in true_header.columns[1:]
        if str(g) in set(map(str, pred_header.columns[1:]))
    ]
    if genes is None:
        genes = available_genes
    else:
        genes = [str(g) for g in genes]
        missing = [gene for gene in genes if gene not in available_genes]
        if missing:
            raise ValueError(
                f"The requested shared gene set is missing from {true_path.parent}: "
                f"{missing[:10]}{'...' if len(missing) > 10 else ''}"
            )
    if not genes:
        raise ValueError(f"No shared genes between {true_path} and {pred_path}")

    selected = tuple(selected_cells)
    usecols = [true_id_col, *genes]
    numeric_dtype = {gene: np.float32 for gene in genes}

    true_df = pd.read_csv(true_path, usecols=usecols, dtype={true_id_col: str, **numeric_dtype})
    pred_df = pd.read_csv(pred_path, usecols=usecols, dtype={pred_id_col: str, **numeric_dtype})
    true_df = true_df.drop_duplicates(true_id_col).set_index(true_id_col)
    pred_df = pred_df.drop_duplicates(pred_id_col).set_index(pred_id_col)

    common = [cell for cell in selected if cell in true_df.index and cell in pred_df.index]
    if not common:
        raise ValueError(f"No selected cells remain for {true_path.parent}")

    true_mat = true_df.loc[common, genes].to_numpy(dtype=np.float32)
    pred_mat = pred_df.loc[common, genes].to_numpy(dtype=np.float32)
    return true_mat, pred_mat, len(genes)


def standardize_columns(matrix: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = np.nanmean(matrix, axis=0, keepdims=True)
    std = np.nanstd(matrix, axis=0, keepdims=True)
    return (matrix - mean) / np.maximum(std, eps)


def row_cosine_similarity(true_mat: np.ndarray, pred_mat: np.ndarray) -> np.ndarray:
    true_scaled = standardize_columns(true_mat)
    pred_scaled = standardize_columns(pred_mat)
    dot = np.nansum(true_scaled * pred_scaled, axis=1)
    true_norm = np.sqrt(np.nansum(true_scaled * true_scaled, axis=1))
    pred_norm = np.sqrt(np.nansum(pred_scaled * pred_scaled, axis=1))
    return dot / np.maximum(true_norm * pred_norm, 1e-12)


def coordinates(reference_h5ad: Path, cell_ids: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    reference = ad.read_h5ad(reference_h5ad, backed="r")
    required = {"spatial_x", "spatial_y"}
    if not required.issubset(reference.obs.columns):
        raise KeyError(f"{reference_h5ad} must contain spatial_x and spatial_y in .obs")
    obs = reference.obs.loc[list(cell_ids), ["spatial_x", "spatial_y"]]
    return obs["spatial_x"].to_numpy(), obs["spatial_y"].to_numpy()


def calculate_maps(tissue: TissueSpec) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, int]]:
    maps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, int]] = {}
    gene_pools = {method.label: method_shared_genes(method) for method in tissue.methods}
    equal_gene_count = min(len(genes) for genes in gene_pools.values())
    if equal_gene_count == 0:
        counts = ", ".join(f"{label}={len(genes)}" for label, genes in gene_pools.items())
        raise RuntimeError(f"No usable genes for {tissue.label}: {counts}")
    print(
        f"{tissue.panel} equal gene count: {equal_gene_count:,} genes per model; "
        f"{GENE_SUBSET_REPLICATES} random subsets"
    )
    rng = np.random.default_rng(GENE_SUBSET_SEED + ord(tissue.panel))

    for method in tissue.methods:
        true_path = find_single_file(method.result_dir, "X_true")
        pred_path = find_single_file(method.result_dir, "X_pred")
        cell_ids = paired_cell_ids(tissue.reference_h5ad, method)
        x, y = coordinates(tissue.reference_h5ad, cell_ids)
        gene_pool = gene_pools[method.label]
        true_mat, pred_mat, gene_count = read_expression_pair(
            true_path,
            pred_path,
            cell_ids,
            genes=gene_pool,
        )
        subset_scores = []
        for _ in range(GENE_SUBSET_REPLICATES):
            selected_indices = np.sort(
                rng.choice(len(gene_pool), size=equal_gene_count, replace=False)
            )
            subset_scores.append(
                row_cosine_similarity(
                    true_mat[:, selected_indices],
                    pred_mat[:, selected_indices],
                )
            )
        similarity = np.nanmedian(np.stack(subset_scores, axis=0), axis=0)
        mean_similarity = float(np.nanmean(similarity))
        maps[method.label] = (
            x,
            y,
            np.clip(similarity, 0.0, 1.0),
            mean_similarity,
            equal_gene_count,
        )
        print(
            f"{tissue.panel} {method.label}: cells={len(similarity):,}, "
            f"genes={equal_gene_count:,}, median-of-{GENE_SUBSET_REPLICATES} mean cosine={mean_similarity:.3f}"
        )

    return maps


def plot_composite(output_prefix: Path) -> None:
    tissues = tissue_specs()
    results = [calculate_maps(tissue) for tissue in tissues]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(17.5, 6.8), dpi=300)
    grid = fig.add_gridspec(
        nrows=2,
        ncols=8,
        width_ratios=[1, 1, 1, 1, 1, 1, 1, 0.16],
        height_ratios=[1, 1],
        left=0.008,
        right=0.955,
        top=0.86,
        bottom=0.07,
        wspace=0.10,
        hspace=0.24,
    )

    norm = Normalize(vmin=0.0, vmax=1.0)
    cmap = plt.get_cmap("plasma_r")

    for row, (tissue, maps) in enumerate(zip(tissues, results)):
        tissue_y = 0.895 if row == 0 else 0.475
        fig.text(
            0.50,
            tissue_y,
            tissue.label.replace("\n", " "),
            ha="center",
            va="center",
            fontsize=13,
        )

        for col, method in enumerate(tissue.methods):
            ax = fig.add_subplot(grid[row, col])
            x, y, similarity, mean_similarity, gene_count = maps[method.label]
            ax.scatter(
                x,
                y,
                c=similarity,
                cmap=cmap,
                norm=norm,
                s=2.0,
                linewidths=0,
                rasterized=True,
            )
            if row == 0:
                ax.set_title(method.label, fontsize=12, pad=3)
            ax.text(
                0.50,
                0.025,
                f"median = {mean_similarity:.3f}",
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=13,
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.85},
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
            ax.set_aspect("equal", adjustable="box")
            ax.invert_yaxis()

    cbar_ax = fig.add_subplot(grid[:, 7])
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax)
    colorbar.set_label("Cosine similarity", fontsize=13)
    colorbar.ax.tick_params(labelsize=10)

    fig.suptitle(
        "Cell-level cosine similarity between measured and imputed expression",
        fontsize=18.2,
        y=0.95,
    )
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(output_prefix.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"Wrote {output_prefix.with_suffix('.png')}")
    print(f"Wrote {output_prefix.with_suffix('.pdf')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path(__file__).resolve().parent / "figure4_ab_with_pasta",
        help="Output path without extension; PNG and PDF are written.",
    )
    args = parser.parse_args()
    plot_composite(args.output_prefix.resolve())


if __name__ == "__main__":
    main()
