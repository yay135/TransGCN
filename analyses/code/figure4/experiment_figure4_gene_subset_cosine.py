"""Test how sensitive Figure 4 per-cell cosine similarity is to gene choice.

For each tissue and method, this script repeatedly samples the same number of
genes from that method's true/predicted gene overlap, calculates the per-cell
cosine similarity, and summarizes the distribution of the mean cosine score.

The exported files do not have an exact common gene identity across all
methods. Therefore, each replicate uses an equal number of genes, while the
identities are sampled from each method's own available true/predicted overlap.

Run from any directory, for example:
    python experiment_figure4_gene_subset_cosine.py --iterations 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from plot_figure4_ab_with_pasta import (
    MAX_CELLS,
    TissueSpec,
    coordinates,
    find_single_file,
    method_shared_genes,
    paired_cell_ids,
    read_expression_pair,
    row_cosine_similarity,
    tissue_specs,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "figure4_gene_subset_experiment"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repeat Figure 4 cosine similarity using random equal-size gene subsets."
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=20,
        help="Number of random gene subsets per tissue and method (default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260913,
        help="Seed for reproducible gene-subset sampling (default: 20260913).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for per-iteration and summary CSV files.",
    )
    return parser.parse_args()


def prepare_tissue(tissue: TissueSpec) -> tuple[int, dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Cache gene pools and paired cells, returning the tissue target count."""

    gene_pools = {method.label: method_shared_genes(method) for method in tissue.methods}
    target_count = min(len(genes) for genes in gene_pools.values())
    if target_count == 0:
        counts = ", ".join(f"{label}={len(genes)}" for label, genes in gene_pools.items())
        raise RuntimeError(f"No usable genes for {tissue.label}: {counts}")

    cells = {method.label: paired_cell_ids(tissue.reference_h5ad, method) for method in tissue.methods}
    return target_count, gene_pools, cells


def summarize_scores(scores: np.ndarray) -> dict[str, float]:
    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return {
            "mean_cosine": np.nan,
            "median_cosine": np.nan,
            "min_cell_cosine": np.nan,
            "max_cell_cosine": np.nan,
            "p05_cell_cosine": np.nan,
            "p95_cell_cosine": np.nan,
            "n_cells": 0,
        }
    return {
        "mean_cosine": float(np.mean(finite)),
        "median_cosine": float(np.median(finite)),
        "min_cell_cosine": float(np.min(finite)),
        "max_cell_cosine": float(np.max(finite)),
        "p05_cell_cosine": float(np.percentile(finite, 5)),
        "p95_cell_cosine": float(np.percentile(finite, 95)),
        "n_cells": int(finite.size),
    }


def run_experiment(tissues: tuple[TissueSpec, ...], iterations: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    replicate_rows: list[dict[str, object]] = []
    cell_rows: list[dict[str, object]] = []

    for tissue in tissues:
        target_count, gene_pools, cell_sets = prepare_tissue(tissue)
        print(f"{tissue.panel} {tissue.label}: {target_count:,} genes per method; {iterations} subsets")

        for method in tissue.methods:
            true_path = find_single_file(method.result_dir, "X_true")
            pred_path = find_single_file(method.result_dir, "X_pred")
            cells = cell_sets[method.label]
            gene_pool = gene_pools[method.label]

            # Read each method's full available overlap once. Every replicate
            # then selects columns from these cached matrices.
            true_mat, pred_mat, _ = read_expression_pair(
                true_path,
                pred_path,
                cells,
                genes=gene_pool,
            )
            if len(gene_pool) < target_count:
                raise RuntimeError(
                    f"{method.label} has only {len(gene_pool)} usable genes, below target {target_count}"
                )

            for iteration in range(1, iterations + 1):
                selected_indices = np.sort(
                    rng.choice(len(gene_pool), size=target_count, replace=False)
                )
                selected_genes = tuple(gene_pool[index] for index in selected_indices)
                scores = row_cosine_similarity(
                    true_mat[:, selected_indices],
                    pred_mat[:, selected_indices],
                )
                summary = summarize_scores(scores)
                replicate_rows.append(
                    {
                        "panel": tissue.panel,
                        "tissue": tissue.label.replace("\n", " "),
                        "method": method.label,
                        "iteration": iteration,
                        "gene_count": target_count,
                        "gene_pool_size": len(gene_pool),
                        "selected_genes": ";".join(selected_genes),
                        **summary,
                    }
                )
                cell_rows.extend(
                    {
                        "panel": tissue.panel,
                        "tissue": tissue.label.replace("\n", " "),
                        "method": method.label,
                        "iteration": iteration,
                        "cell_id": cell_id,
                        "cosine_similarity": float(score),
                    }
                    for cell_id, score in zip(cells, scores)
                    if np.isfinite(score)
                )

            print(f"  {method.label}: {len(cells):,} cells from {len(gene_pool):,} available genes")

    replicates = pd.DataFrame(replicate_rows)
    cell_scores = pd.DataFrame(cell_rows)
    return replicates, cell_scores


def make_summary(replicates: pd.DataFrame) -> pd.DataFrame:
    grouped = replicates.groupby(["panel", "tissue", "method", "gene_count"], sort=False)
    summary = grouped["mean_cosine"].agg(
        mean_across_subsets="mean",
        sd_across_subsets="std",
        minimum_across_subsets="min",
        maximum_across_subsets="max",
    ).reset_index()
    summary["range_across_subsets"] = (
        summary["maximum_across_subsets"] - summary["minimum_across_subsets"]
    )
    return summary


def main() -> None:
    args = parse_args()
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    replicates, cell_scores = run_experiment(tissue_specs(), args.iterations, args.seed)
    summary = make_summary(replicates)

    replicates_path = args.output_dir / "figure4_gene_subset_replicates.csv"
    summary_path = args.output_dir / "figure4_gene_subset_summary.csv"
    cell_path = args.output_dir / "figure4_gene_subset_cell_scores.csv"
    replicates.to_csv(replicates_path, index=False)
    summary.to_csv(summary_path, index=False)
    cell_scores.to_csv(cell_path, index=False)

    print("\nRange of mean per-cell cosine scores across random gene subsets:")
    display_columns = [
        "panel",
        "method",
        "gene_count",
        "mean_across_subsets",
        "minimum_across_subsets",
        "maximum_across_subsets",
        "range_across_subsets",
    ]
    print(summary[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nWrote: {replicates_path}")
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {cell_path}")


if __name__ == "__main__":
    main()
