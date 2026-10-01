"""Rebuild Figure 2H-L network panels from bundled edge matrices.

The original R plotting script reads Parquet matrices that are not present in
the current workspace. This portable script uses the local compressed NumPy
matrices and the manuscript-era fixed display cutoffs for panels 2H-J, and the
upper-triangle 95th percentile for panels 2K-L:

* Figure 2H: correlation abs(score) >= 0.7
* Figure 2I: covariance abs(score) >= 1.5
* Figure 2J: inverse RMAD abs(score) >= 50
* Figures 2K-L: top 5% absolute correlation, covariance, and inverse-RMAD scores

It writes corrected versions of the RMAD network, Venn diagram, and graph
summary panels with explicit ``Inverse RMAD`` labels.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys

import igraph as ig
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.colors import to_rgba


# Panel 2J is an illustrative clustering view rather than an edge-count plot.
# This fixed cutoff yields a sparse full graph comparable in scale to panels 2H-I
# (which also use fixed score cutoffs rather than percentile-based edge counts).
DISPLAY_THRESHOLDS = {
    "correlation": 0.7,
    "covariance": 1.5,
    "inverse_rmad": 50.0,
}
MATRIX_FILES = {
    "correlation": "HOMO_SAPIENS.tsv_cor.npy.gz",
    "covariance": "HOMO_SAPIENS.tsv_cov.npy.gz",
    "inverse_rmad": "HOMO_SAPIENS.tsv_ratio_MAD_inv.npy.gz",
}
NETWORK_TITLES = {"correlation": "Correlation", "covariance": "Covariance", "inverse_rmad": "Inverse RMAD"}
GGPLOT_DISCRETE_COLOURS = np.array([
    "#F8766D", "#00BA38", "#619CFF", "#00BFC4",
    "#C77CFF", "#F564E3", "#A3A500", "#E38900",
])


def upper_values(matrix: np.ndarray) -> np.ndarray:
    """Return upper-triangle values without allocating index arrays."""
    n = matrix.shape[0]
    values = np.empty(n * (n - 1) // 2, dtype=np.float32)
    offset = 0
    for row in range(n - 1):
        row_values = matrix[row, row + 1:]
        end = offset + row_values.size
        values[offset:end] = row_values
        offset = end
    return values


def selected_edges(matrix: np.ndarray, threshold: float) -> np.ndarray:
    """Encode selected undirected edges as i*n+j for compact set operations."""
    n = matrix.shape[0]
    chunks: list[np.ndarray] = []
    for row in range(n - 1):
        values = np.abs(matrix[row, row + 1:])
        columns = np.flatnonzero(np.isfinite(values) & (values >= threshold)) + row + 1
        if columns.size:
            chunks.append(row * n + columns.astype(np.int64))
    if not chunks:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(chunks)


def edge_weights(matrix: np.ndarray, encoded: np.ndarray, n: int) -> np.ndarray:
    """Return absolute matrix scores aligned to row-major encoded edges."""
    rows = encoded // n
    columns = encoded % n
    return np.abs(matrix[rows, columns]).astype(np.float32, copy=False)


def hash_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def load_edges(path: Path, mode: str, fixed_threshold: float | None = None) -> tuple[np.ndarray, float, int]:
    with gzip.open(path, "rb") as handle:
        matrix = np.load(handle)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected a square matrix: {path} -> {matrix.shape}")

    if fixed_threshold is None:
        values = np.abs(upper_values(matrix))
        values = values[np.isfinite(values) & (values > 0)]
        quantile_cutoff = float(np.quantile(values, 0.95))
        threshold = max(0.4, quantile_cutoff)
    else:
        threshold = fixed_threshold

    edges = selected_edges(matrix, threshold)
    return edges, threshold, matrix.shape[0]


def load_top5_edges(path: Path) -> tuple[np.ndarray, float, int]:
    """Load the exact upper-triangle top 5% edge set used in original Figure 2K."""
    with gzip.open(path, "rb") as handle:
        matrix = np.load(handle)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected a square matrix: {path} -> {matrix.shape}")
    values = np.abs(upper_values(matrix))
    values = values[np.isfinite(values)]
    threshold = float(np.quantile(values, 0.95))
    return selected_edges(matrix, threshold), threshold, matrix.shape[0]


def pairs(encoded: np.ndarray, n: int) -> np.ndarray:
    return np.column_stack((encoded // n, encoded % n)).astype(np.int32, copy=False)


def graph_from_edges(encoded: np.ndarray, n: int, weights: np.ndarray | None = None) -> ig.Graph:
    # igraph accepts a NumPy array of integer pairs without Python tuple/list
    # expansion, which is important for the multi-million-edge matrices.
    graph = ig.Graph(n=n, edges=pairs(encoded, n), directed=False)
    if weights is not None:
        graph.es["weight"] = weights.astype(float, copy=False)
    return graph


def communities(graph: ig.Graph) -> np.ndarray:
    if graph.ecount() == 0:
        return np.arange(graph.vcount(), dtype=np.int32)
    weights = graph.es["weight"] if "weight" in graph.edge_attributes() else None
    membership = graph.community_multilevel(weights=weights).membership
    return np.asarray(membership, dtype=np.int32)


def graph_summary(
    encoded: np.ndarray,
    n: int,
    weights: np.ndarray | None = None,
    min_degree: int = 1,
) -> tuple[int, float]:
    graph = graph_from_edges(encoded, n, weights)
    keep_nodes = np.flatnonzero(np.asarray(graph.degree()) >= min_degree)
    graph = graph.induced_subgraph(keep_nodes)
    membership = communities(graph)
    _, counts = np.unique(membership, return_counts=True)
    return int(counts.size), float(counts.mean())


def draw_network(
    encoded: np.ndarray,
    n: int,
    weights: np.ndarray,
    title: str,
    output: Path,
    min_weighted_degree: float = 0.0,
    draw_edges: bool = True,
) -> None:
    """Draw a fixed-threshold, weighted network as in legacy graph_cluster.R."""
    graph = graph_from_edges(encoded, n, weights)
    strengths = np.asarray(graph.strength(weights="weight")) if graph.ecount() else np.zeros(graph.vcount())
    keep_nodes = np.flatnonzero(strengths > min_weighted_degree)
    graph = graph.induced_subgraph(keep_nodes)
    membership = communities(graph)
    layout = np.asarray(
        graph.layout_fruchterman_reingold(
            niter=300,
            grid=False,
            weights=graph.es["weight"] if graph.ecount() else None,
        )
    )

    fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
    if graph.ecount() and draw_edges:
        from matplotlib.collections import LineCollection

        edge_pairs = np.asarray(graph.get_edgelist(), dtype=np.int32)
        segments = layout[edge_pairs]
        edge_weights_array = np.asarray(graph.es["weight"], dtype=np.float64)
        lo, hi = float(edge_weights_array.min()), float(edge_weights_array.max())
        alpha = np.full(edge_weights_array.shape, 0.55) if hi <= lo else 0.10 + 0.90 * (edge_weights_array - lo) / (hi - lo)
        edge_colors = np.tile(to_rgba("#999999"), (len(alpha), 1))
        edge_colors[:, 3] = alpha
        lines = LineCollection(segments, colors=edge_colors, linewidths=0.18, rasterized=True, zorder=1)
        ax.add_collection(lines)
    colors = GGPLOT_DISCRETE_COLOURS[membership % len(GGPLOT_DISCRETE_COLOURS)]
    ax.scatter(layout[:, 0], layout[:, 1], s=24, c=colors, linewidths=0, alpha=0.9, zorder=2)
    ax.set_title(title, fontsize=14, loc="left")
    ax.set_xlabel("FR X")
    ax.set_ylabel("FR Y")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"{title} fixed-cutoff graph: {graph.vcount()} nodes; {graph.ecount()} edges")


def process_matrix(
    edge_root: Path,
    key: str,
    output_dir: Path,
) -> tuple[np.ndarray, float, int, tuple[str, int, float], dict[str, object]]:
    """Read one matrix, rebuild its fixed-cutoff and top-5% graph results."""
    path = edge_root / MATRIX_FILES[key]
    with gzip.open(path, "rb") as handle:
        matrix = np.load(handle)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected a square matrix: {path} -> {matrix.shape}")

    n = int(matrix.shape[0])
    upper = upper_values(matrix)
    absolute_upper = np.abs(upper)
    del upper
    absolute_upper = absolute_upper[np.isfinite(absolute_upper)]
    top5_threshold = float(np.quantile(absolute_upper, 0.95, method="linear"))
    del absolute_upper

    top5 = selected_edges(matrix, top5_threshold)
    top5_weights = edge_weights(matrix, top5, n)
    summary = (NETWORK_TITLES[key], *graph_summary(top5, n, top5_weights))

    display_threshold = DISPLAY_THRESHOLDS[key]
    display = selected_edges(matrix, display_threshold)
    display_weights = edge_weights(matrix, display, n)
    draw_network(
        display,
        n,
        display_weights,
        NETWORK_TITLES[key],
        output_dir / {
            "correlation": "cor_graph_400k.png",
            "covariance": "cov_graph_400k.png",
            "inverse_rmad": "mad_graph_400k_inverse_rmad.png",
        }[key],
        min_weighted_degree=1.0 if key == "correlation" else 0.0,
        draw_edges=key != "inverse_rmad",
    )
    record: dict[str, object] = {
        "matrix": path.name,
        "matrix_shape": [n, n],
        "display_threshold_abs_score": display_threshold,
        "minimum_weighted_degree_exclusive": 1.0 if key == "correlation" else 0.0,
        "display_edges_drawn": key != "inverse_rmad",
        "display_edge_count": int(display.size),
        "top5_type7_threshold_abs_score": top5_threshold,
        "top5_edge_count": int(top5.size),
        "size_bytes": path.stat().st_size,
    }
    return top5, top5_threshold, n, summary, record


def fmt_count(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def venn_plot(edge_sets: list[np.ndarray], labels: list[str], output: Path) -> dict[str, int]:
    a, b, c = edge_sets
    n123 = np.intersect1d(np.intersect1d(a, b), c).size
    n12 = np.intersect1d(a, b).size - n123
    n13 = np.intersect1d(a, c).size - n123
    n23 = np.intersect1d(b, c).size - n123
    a_only = a.size - (n12 + n13 + n123) - n123 + n123
    b_only = b.size - (n12 + n23 + n123) - n123 + n123
    c_only = c.size - (n13 + n23 + n123) - n123 + n123
    values = [a_only, b_only, c_only, n12, n13, n23, n123]

    fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
    circles = [
        Circle((0.38, 0.55), 0.31, color="skyblue", alpha=0.55),
        Circle((0.62, 0.55), 0.31, color="salmon", alpha=0.55),
        Circle((0.50, 0.38), 0.31, color="palegreen", alpha=0.55),
    ]
    for circle in circles:
        ax.add_patch(circle)
        circle.set_edgecolor("black")
        circle.set_linewidth(1.2)
    # One value per exclusive Venn compartment: correlation-only,
    # covariance-only, inverse-RMAD-only, each pairwise overlap, then all three.
    positions = [(0.18, 0.63), (0.82, 0.63), (0.50, 0.16), (0.50, 0.75), (0.30, 0.42), (0.70, 0.42), (0.50, 0.52)]
    font_sizes = [13, 13, 13, 12, 10, 10, 10]
    for (x, y), value, font_size in zip(positions, values, font_sizes):
        ax.text(x, y, fmt_count(int(value)), ha="center", va="center", fontsize=font_size, fontweight="bold" if value == n123 else "normal")
    ax.text(0.22, 0.92, labels[0], ha="center", fontsize=12)
    ax.text(0.78, 0.92, labels[1], ha="center", fontsize=12)
    ax.text(0.50, 0.03, labels[2], ha="center", fontsize=12)
    ax.set_xlim(0.02, 0.98)
    ax.set_ylim(0.00, 0.98)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return {"correlation_only": int(a_only), "covariance_only": int(b_only), "inverse_rmad_only": int(c_only), "all_three": int(n123)}


def summary_plot(summaries: list[tuple[str, int, float]], output: Path) -> None:
    labels = [item[0] for item in summaries]
    cluster_counts = [item[1] for item in summaries]
    average_sizes = [item[2] for item in summaries]
    x_counts = np.arange(len(labels)) * 0.75
    x_sizes = np.array([0.30, 0.75, 1.20])
    fig, (ax_counts, ax_sizes) = plt.subplots(
        1, 2, figsize=(4, 4), dpi=300,
        gridspec_kw={"width_ratios": [0.7, 1.3]},
    )
    fig.suptitle("Graph Summary", fontsize=16)

    count_bars = ax_counts.bar(x_counts, cluster_counts, width=0.32, color="#4C72B0")
    ax_counts.set_title("Cluster Count", fontsize=12)
    ax_counts.set_ylabel("count")
    ax_counts.set_xticks(x_counts, labels, rotation=30, ha="right")
    ax_counts.set_ylim(0, max(cluster_counts) * 1.3)
    ax_counts.bar_label(count_bars, labels=[str(value) for value in cluster_counts], padding=3, fontsize=9)

    # The right subplot is wider, so use a proportionally narrower data width
    # to keep both sets of bars the same apparent width.
    size_bars = ax_sizes.bar(x_sizes, average_sizes, width=0.15, color="#DD8452")
    ax_sizes.set_title("Average Cluster Size", fontsize=12)
    ax_sizes.set_ylabel("genes per cluster")
    ax_sizes.set_xticks(x_sizes, labels, rotation=30, ha="right")
    ax_sizes.set_xlim(0, 1.5)
    ax_sizes.set_ylim(0, max(average_sizes) * 1.3)
    ax_sizes.bar_label(size_bars, labels=[f"{value:,.0f}" for value in average_sizes], padding=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    package_root = Path(__file__).resolve().parents[3]
    parser.add_argument("--root", type=Path, default=package_root / "edges")
    parser.add_argument("--output-dir", type=Path, default=package_root / "analyses" / "outputs" / "figure2network")
    parser.add_argument("--hash-inputs", action="store_true", help="SHA-256 hash edge matrices (about 2.3 GB compressed).")
    args = parser.parse_args()
    # Make Louvain membership and the Fruchterman-Reingold layout reproducible.
    ig.set_random_number_generator(random.Random(20260912))
    root = args.root
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    top5_edges = []
    summaries = []
    matrix_records = []
    expected_n = None
    for key in ("correlation", "covariance", "inverse_rmad"):
        edge_set, cutoff, n, summary, record = process_matrix(root, key, out)
        if expected_n is None:
            expected_n = n
        elif n != expected_n:
            raise ValueError("Correlation, covariance, and inverse RMAD matrices have different dimensions")
        top5_edges.append(edge_set)
        summaries.append(summary)
        matrix_records.append(record)
        print(
            f"{NETWORK_TITLES[key]}: display threshold={record['display_threshold_abs_score']}; "
            f"display edges={record['display_edge_count']:,}; "
            f"top-5% threshold={cutoff:.6g}; top-5% edges={record['top5_edge_count']:,}",
            flush=True,
        )

    overlap = venn_plot(top5_edges, ["Correlation", "Covariance", "Inverse RMAD"], out / "graph_venn_inverse_rmad.png")
    summary_plot(summaries, out / "mjor_inverse_rmad.png")
    print("Venn exclusive/all-three counts:", overlap)
    print("Graph summaries:", summaries)

    if args.hash_inputs:
        for record in matrix_records:
            record["sha256"] = hash_file(root / str(record["matrix"]))
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "igraph_version": ig.__version__,
        "igraph_random_seed": 20260912,
        "network_edge_weights": "absolute source matrix values; Louvain and Fruchterman-Reingold use these weights",
        "top5_quantile": "upper triangle excluding diagonal; NumPy linear interpolation (R type 7 equivalent)",
        "inputs": matrix_records,
        "venn_exclusive_and_all_three_counts": overlap,
        "graph_summaries": [
            {"network": label, "cluster_count": int(count), "mean_genes_per_cluster": float(mean_size)}
            for label, count, mean_size in summaries
        ],
        "outputs": [
            "cor_graph_400k.png",
            "cov_graph_400k.png",
            "mad_graph_400k_inverse_rmad.png",
            "graph_venn_inverse_rmad.png",
            "mjor_inverse_rmad.png",
            "figure2network_run_manifest.json",
        ],
    }
    (out / "figure2network_run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
