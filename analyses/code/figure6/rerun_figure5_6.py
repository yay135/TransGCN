"""Refresh the Figure 5 and Figure 6 analysis/plotting pipelines.

This is an orchestration script only: it consumes the benchmark files already
downloaded into the workspace, rebuilds the Figure 5 variance summaries, then
reruns every Figure 6 clustering and spatial-segmentation panel, including
PASTA, before composing the updated panel grids.

Run Figure 6 actions from any directory through the environment launcher, for example:
    bash analyses/run_with_figure6_env.sh python analyses/code/figure6/rerun_figure5_6.py --plot-only

Use ``--figure5-only`` or ``--figure6-only`` when only one figure needs a
refresh. Use ``--plot-only`` (or ``--skip-pipelines``) to reuse existing
benchmark outputs and regenerate plots without rerunning the analyses. The
script does not rerun model training or download data.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path


PLOT_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
FIGURE6_CONDA_ENV = "figure6_windows_stack_linux"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "figure5_6"
NUMBA_CACHE_DIR = DEFAULT_OUTPUT_DIR / ".numba_cache"
os.environ.setdefault("NUMBA_CACHE_DIR", str(NUMBA_CACHE_DIR))

FIGURE6_LABELS = {
    "pred_selected_genes_transgcn_extend_.._GSE205506_Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad": "TransGCN",
    "pred_hvgs_graphst.csv.conformed": "GraphST",
    "pred_hvgs_seurat.csv.conformed": "Seurat",
    "pred_hvgs_mnn.csv.conformed": "SpaGE",
    "pred_hvgs_stplus.csv.conformed": "stPlus",
    "pred_hvgs_tangram.csv.conformed": "Tangram",
    "pred_hvgs_pasta.csv.conformed": "PASTA",
    "Xenium_V1_hColon_Cancer_Base_FFPE_outs": "Original Xenium",
    "graphst": "GraphST",
    "pasta": "PASTA",
    "seurat": "Seurat",
    "spage_mnn": "SpaGE",
    "stplus": "stPlus",
    "tangram": "Tangram",
    "transgcn": "TransGCN",
}


def figure6_label(filename: str) -> str:
    """Resolve labels for current and legacy Figure 6 summary filenames."""
    stem = Path(str(filename)).stem
    for candidate in (stem, stem.removeprefix("X_")):
        if candidate in FIGURE6_LABELS:
            return FIGURE6_LABELS[candidate]
    return str(filename)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_figure5() -> None:
    """Recompute both Xenium and Visium HD Figure 5 panels and tables."""
    script = PLOT_DIR / "hexbin_variance_vs_perf.py"
    jobs = (
        (
            "data_for_confidence_per_gene_xe",
            "gene_corr_variance_by_tissue_xe.csv",
            "confidence_performance_xe.png",
            "Xenium",
        ),
        (
            "data_for_confidence_per_gene_vi",
            "gene_corr_variance_by_tissue_vi.csv",
            "confidence_performance_vi.png",
            "Visium HD",
        ),
    )
    for root_dir, out_csv, out_png, platform in jobs:
        command = [
            sys.executable,
            str(script),
            "--root_dir", str(PLOT_DIR / root_dir),
            "--out_csv", str(PLOT_DIR / out_csv),
            "--out_png", str(PLOT_DIR / out_png),
            "--platform", platform,
        ]
        print(f"[Figure 5] {platform}", flush=True)
        subprocess.run(command, cwd=PLOT_DIR, check=True)


def plot_figure5(output_dir: Path | None = None) -> None:
    """Regenerate Figure 5 PNGs from the existing summary CSVs only."""
    import numpy as np
    import pandas as pd

    output_dir = (output_dir or DEFAULT_OUTPUT_DIR / "figure5").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    hexbin = load_module("hexbin_variance_vs_perf", PLOT_DIR / "hexbin_variance_vs_perf.py")
    jobs = (
        ("gene_corr_variance_by_tissue_xe.csv", "confidence_performance_xe.png", "Xenium"),
        ("gene_corr_variance_by_tissue_vi.csv", "confidence_performance_vi.png", "Visium HD"),
    )
    for csv_name, png_name, platform in jobs:
        csv_path = PLOT_DIR / csv_name
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        results = pd.read_csv(csv_path)
        panel_r_map = {}
        for tissue_name, sub in results.groupby("tissue", sort=False):
            sub = sub.replace([np.inf, -np.inf], np.nan).dropna(
                subset=["gene_corr", "avg_gene_confidence"]
            )
            if len(sub) >= 2:
                panel_r_map[tissue_name] = hexbin.pearsonr(
                    sub["gene_corr"], sub["avg_gene_confidence"]
                )
            else:
                panel_r_map[tissue_name] = (np.nan, np.nan)
        hexbin.make_faceted_hexbin(
            results,
            panel_r_map,
            output_dir / png_name,
            platform,
            gridsize=20,
        )
        print(f"[Figure 5] replotted from {csv_path.name}", flush=True)


def plot_figure6_ari(
    summary_path: Path | None = None,
    output_dir: Path | None = None,
) -> None:
    """Plot ARI of each segmentation against the Original Xenium labels."""
    import matplotlib.pyplot as plt
    import pandas as pd

    summary_path = summary_path or (
        PLOT_DIR / "figs_tissue" / "tissue_segmentation_summary_with_ari_pasta.csv"
    )
    output_dir = (output_dir or DEFAULT_OUTPUT_DIR / "figure6").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Missing ARI summary: {summary_path}. Run once without --plot-only first."
        )

    summary = pd.read_csv(summary_path)
    values = pd.to_numeric(summary["ARI"], errors="coerce")
    valid = values.notna()
    summary = summary.loc[valid].copy()
    summary["ARI"] = values.loc[valid].to_numpy()
    summary["method"] = [
        FIGURE6_LABELS.get(Path(str(file)).stem, str(file))
        for file in summary["file"]
    ]
    summary = summary.sort_values("ARI")
    summary[["method", "file", "ARI"]].to_csv(
        output_dir / "ari_vs_original_xenium.csv", index=False
    )

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3, 3))
    bars = ax.barh(
        summary["method"],
        summary["ARI"],
        height=0.6,
        linewidth=0.8,
        edgecolor="black",
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("")
    ax.set_title("Adjusted Rand Index")
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, value in zip(bars, summary["ARI"]):
        ax.text(
            value + (0.02 if value >= 0 else -0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            ha="left",
            fontsize=9,
        )
    fig.tight_layout()
    output = output_dir / "ari_vs_original_xenium.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure 6] ARI plot saved to {output}", flush=True)


def _convert_pasta() -> Path:
    """Convert PASTA's masked prediction CSV into a Figure 6 AnnData file."""
    converter = load_module(
        "convert_csv_h5ad", ROOT / "preprocess" / "convert_csv_h5ad.py"
    )
    csv_path = ROOT / "analyses" / "colon cancer" / "results_xenium_pasta" / "X_pred_masked_pasta.csv"
    reference = ROOT / "data" / "prepared_tangram" / "colon_cancer" / "colon_xenium.h5ad"
    output = (
        DEFAULT_OUTPUT_DIR
        / "figure6"
        / "inputs"
        / "pred_hvgs_pasta.csv.conformed.h5ad"
    )
    for path in (csv_path, reference):
        if not path.is_file():
            raise FileNotFoundError(path)

    converter.csv_to_h5ad_subsampled(
        csv_path=csv_path,
        ref_h5ad_path=reference,
        out_h5ad_path=output,
        n_cells=10_000,
        n_genes=10_000,
        seed=0,
        sep=",",
        chunksize=50_000,
        dtype="float32",
        cell_id_col=None,
        make_sparse=False,
    )
    return output


def _common_genes(paths, ad) -> list[str]:
    """Find common genes without loading expression matrices into memory."""
    common = None
    for path in paths:
        view = ad.read_h5ad(path, backed="r")
        names = set(map(str, view.var_names))
        common = names if common is None else common & names
        view.file.close()
    if not common:
        raise ValueError("Figure 6 inputs have no common genes.")
    return sorted(common)


def run_figure6() -> None:
    """Rerun all Figure 6 panels and build both legacy and PASTA grids."""
    NUMBA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pasta_h5ad = _convert_pasta()

    leiden = load_module("leiden_bench", PLOT_DIR / "leiden_bench.py")
    tissue = load_module("tissue_seg_bench", PLOT_DIR / "tissue_seg_bench.py")
    # Keep resource use predictable and avoid the non-writable user Numba cache.
    leiden.sc.settings.n_jobs = 1
    tissue.sc.settings.n_jobs = 1

    original = [ROOT / "data" / "original" / "colon_cancer" / "Xenium" / "Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad"]
    benchmark_methods = [
        PLOT_DIR
        / "knn_distance_bench"
        / "other"
        / "results_graphst"
        / "pred_hvgs_graphst.csv.conformed.h5ad",
        PLOT_DIR
        / "knn_distance_bench"
        / "other"
        / "results_seurat"
        / "pred_hvgs_seurat.csv.conformed.h5ad",
        PLOT_DIR
        / "knn_distance_bench"
        / "other"
        / "results_spage_mnn"
        / "pred_hvgs_mnn.csv.conformed.h5ad",
        PLOT_DIR
        / "knn_distance_bench"
        / "other"
        / "results_stplus"
        / "pred_hvgs_stplus.csv.conformed.h5ad",
        PLOT_DIR
        / "knn_distance_bench"
        / "other"
        / "results_tangram"
        / "pred_hvgs_tangram.csv.conformed.h5ad",
        PLOT_DIR
        / "knn_distance_bench"
        / "transgcn"
        / "results_transg_multi_edge"
        / "pred_selected_genes_transgcn_extend_.._GSE205506_Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad.h5ad",
    ]
    required = [*original, *benchmark_methods, pasta_h5ad]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Figure 6 input(s):\n" + "\n".join(missing))

    import anndata as ad
    import numpy as np
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score

    # PASTA contains only its masked prediction genes (18 in the current
    # result), so do not let it shrink the shared feature space used by the
    # six established methods. It is clustered separately below.
    common_genes = _common_genes(benchmark_methods, ad)
    pcs = max(2, min(30, len(common_genes) - 1))
    print(f"[Figure 6] {len(common_genes)} common genes; PCA components={pcs}", flush=True)

    labels = FIGURE6_LABELS

    leiden_dir = PLOT_DIR / "leiden_benchmarks"
    tissue_dir = PLOT_DIR / "figs_tissue"
    org_leiden, _ = leiden.leiden_plot_and_silhouette(
        original,
        out_dir=leiden_dir,
        summary_csv=str(leiden_dir / "silhouette_summary.csv"),
        use_rep="X_pca",
        n_pcs_if_needed=pcs,
        n_neighbors=30,
        resolution=1.0,
        seed=0,
        silhouette_max_cells=10_000,
        # The original Xenium file preserves uppercase gene symbols, whereas
        # the benchmark AnnData files use lowercase symbols. Keep the
        # original on its native feature set; projecting it with the
        # benchmark-only names would produce zero columns.
        project_vars=None,
        tag="original_xe",
        max_cells=10_000,
        f_labs=labels,
    )
    method_leiden, _ = leiden.leiden_plot_and_silhouette(
        benchmark_methods,
        out_dir=leiden_dir,
        summary_csv=str(leiden_dir / "silhouette_summary.csv"),
        use_rep="X_pca",
        n_pcs_if_needed=pcs,
        n_neighbors=50,
        resolution=1.0,
        seed=0,
        silhouette_max_cells=10_000,
        project_vars=common_genes,
        tag="imputed_xe",
        max_cells=10_000,
        f_labs=labels,
    )
    pasta_leiden, _ = leiden.leiden_plot_and_silhouette(
        [pasta_h5ad],
        out_dir=leiden_dir,
        summary_csv=str(leiden_dir / "silhouette_summary.csv"),
        use_rep="X_pca",
        n_pcs_if_needed=15,
        n_neighbors=50,
        resolution=1.0,
        seed=0,
        silhouette_max_cells=10_000,
        project_vars=None,
        tag="imputed_xe",
        max_cells=10_000,
        f_labs=labels,
    )

    org_tissue, org_label_list = tissue.tissue_segmentation_leiden_batch(
        original,
        out_dir=tissue_dir,
        summary_csv=str(tissue_dir / "tissue_segmentation_summary.csv"),
        n_neighbors=30,
        resolution=0.8,
        use_rep="X_pca",
        n_pcs_if_needed=pcs,
        seed=0,
        silhouette_max_cells=10_000,
        max_cells=10_000,
        project_vars=None,
        tag="original_xe",
        return_labels=True,
        f_labs=labels,
    )
    method_tissue, method_label_list = tissue.tissue_segmentation_leiden_batch(
        benchmark_methods,
        out_dir=tissue_dir,
        summary_csv=str(tissue_dir / "tissue_segmentation_summary.csv"),
        n_neighbors=50,
        resolution=0.8,
        use_rep="X_pca",
        n_pcs_if_needed=pcs,
        seed=0,
        silhouette_max_cells=10_000,
        max_cells=10_000,
        project_vars=common_genes,
        tag="imputed_xe",
        return_labels=True,
        f_labs=labels,
    )
    pasta_tissue, pasta_label_list = tissue.tissue_segmentation_leiden_batch(
        [pasta_h5ad],
        out_dir=tissue_dir,
        summary_csv=str(tissue_dir / "tissue_segmentation_summary.csv"),
        n_neighbors=50,
        resolution=0.8,
        use_rep="X_pca",
        n_pcs_if_needed=15,
        seed=0,
        silhouette_max_cells=10_000,
        max_cells=10_000,
        project_vars=None,
        tag="imputed_xe",
        return_labels=True,
        f_labs=labels,
    )

    reference_labels = org_label_list[0]
    aris = []
    all_method_labels = [*method_label_list, *pasta_label_list]
    for current in all_method_labels:
        cells = sorted(set(reference_labels) & set(current))
        aris.append(
            adjusted_rand_score(
                [current[cell] for cell in cells],
                [reference_labels[cell] for cell in cells],
            )
        )
    method_leiden = pd.concat([method_leiden, pasta_leiden], ignore_index=True)
    method_tissue = pd.concat([method_tissue, pasta_tissue], ignore_index=True)
    method_tissue = method_tissue.copy()
    method_tissue["ARI"] = aris
    all_leiden = pd.concat([org_leiden, method_leiden], ignore_index=True)
    all_leiden.to_csv(leiden_dir / "silhouette_summary_with_pasta.csv", index=False)
    method_tissue.to_csv(tissue_dir / "tissue_segmentation_summary_with_ari_pasta.csv", index=False)

    plot_figure6_ari(tissue_dir / "tissue_segmentation_summary_with_ari_pasta.csv")
    plot_figure6()


def plot_figure6(output_dir: Path | None = None) -> None:
    """Regenerate Figure 6 summaries and composites from existing outputs."""
    import pandas as pd

    leiden_dir = PLOT_DIR / "leiden_benchmarks"
    tissue_dir = PLOT_DIR / "figs_tissue"
    output_dir = (output_dir or DEFAULT_OUTPUT_DIR / "figure6").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_summary = leiden_dir / "silhouette_summary_with_pasta.csv"
    if combined_summary.is_file():
        all_leiden = pd.read_csv(combined_summary)
    else:
        original_summary = leiden_dir / "silhouette_summary_original_xe.csv"
        established_summary = leiden_dir / "silhouette_summary.csv"
        pasta_summary = leiden_dir / "silhouette_summary_imputed_xe.csv"
        if not original_summary.is_file():
            raise FileNotFoundError(
                "Missing Figure 6 summaries. Run once without --plot-only first."
            )
        parts = [pd.read_csv(original_summary)]
        if established_summary.is_file():
            established = pd.read_csv(established_summary)
            established = established[
                ~established["file"].astype(str).str.contains("pasta", case=False)
            ]
            if not established.empty:
                parts.append(established)
        if pasta_summary.is_file():
            pasta = pd.read_csv(pasta_summary)
            pasta = pasta[pasta["file"].astype(str).str.contains("pasta", case=False)]
            if not pasta.empty:
                parts.append(pasta)
        all_leiden = pd.concat(parts, ignore_index=True)
        all_leiden.to_csv(output_dir / "silhouette_summary_with_pasta.csv", index=False)

    leiden = load_module("leiden_bench_plot_only", PLOT_DIR / "leiden_bench.py")
    cluster_labels = [figure6_label(str(file)) for file in all_leiden["file"]]
    cluster_values = all_leiden["n_clusters"].tolist()
    for output_name in ("n_clusters_bar.png", "n_clusters_bar_with_pasta.png"):
        leiden.bar_plot(cluster_labels, cluster_values, output_dir / output_name)
    ari_summary = tissue_dir / "tissue_segmentation_summary_with_ari_pasta.csv"
    if not ari_summary.is_file():
        ari_summary = tissue_dir / "tissue_segmentation_summary_with_ari.csv"
    plot_figure6_ari(ari_summary, output_dir)

    composer = load_module("compose_figure6_grid", PLOT_DIR / "compose_figure6_grid.py")
    ag = load_module("compose_figure6_ag", PLOT_DIR / "compose_figure6_ag.py")
    io = load_module("compose_figure6_io", PLOT_DIR / "compose_figure6_io.py")
    composer.compose_grid(
        ag.PANELS,
        leiden_dir,
        output_dir / "figure6_A_G_leiden_umap.png",
        columns=4,
        gutter=24,
        label_size=68,
    )
    composer.compose_grid(
        ag.PANELS_WITH_PASTA,
        leiden_dir,
        output_dir / "figure6_A_H_leiden_umap.png",
        columns=4,
        gutter=24,
        label_size=68,
    )
    composer.compose_grid(
        io.PANELS,
        tissue_dir,
        output_dir / "figure6_I_O_spatial.png",
        columns=4,
        gutter=24,
        label_size=68,
    )
    composer.compose_grid(
        io.PANELS_WITH_PASTA,
        tissue_dir,
        output_dir / "figure6_I_P_spatial.png",
        columns=4,
        gutter=24,
        label_size=68,
    )
    print("[Figure 6] panels, summaries, and composites refreshed.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--figure5-only", action="store_true")
    group.add_argument("--figure6-only", action="store_true")
    parser.add_argument(
        "--plot-only",
        "--skip-pipelines",
        dest="plot_only",
        action="store_true",
        help="Reuse existing benchmark outputs and regenerate plots only",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for --plot-only assets (relative paths are package-root-relative)",
    )
    args = parser.parse_args()
    if not args.figure5_only:
        prefix = os.environ.get("CONDA_PREFIX", "")
        if Path(prefix).name != FIGURE6_CONDA_ENV:
            detected = prefix or "no active Conda environment"
            parser.error(
                f"Figure 6 actions require the dedicated Conda environment "
                f"'{FIGURE6_CONDA_ENV}' (detected: {detected}); launch via "
                "'bash analyses/run_with_figure6_env.sh python "
                "analyses/code/figure6/rerun_figure5_6.py ...'"
            )
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    if not args.plot_only and output_dir.resolve() != DEFAULT_OUTPUT_DIR.resolve():
        parser.error("--output-dir currently applies only with --plot-only")

    if args.plot_only:
        if not args.figure6_only:
            plot_figure5(output_dir / "figure5")
        if not args.figure5_only:
            plot_figure6(output_dir / "figure6")
        return

    if not args.figure6_only:
        run_figure5()
    if not args.figure5_only:
        run_figure6()


if __name__ == "__main__":
    main()
