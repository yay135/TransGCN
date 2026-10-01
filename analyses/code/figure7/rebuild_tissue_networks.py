#!/usr/bin/env python3
"""Rebuild Figure 7C tissue networks and bulk-overlap statistics from package inputs.

The bundled prepared scRNA-seq AnnData files and bulk edge matrices are the direct
inputs. Raw Refinebio and HPCA expression matrices are not included in the package.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
BULK_SUFFIX = {
    "correlation": "_cor.npy.gz",
    "covariance": "_cov.npy.gz",
    "rmad": "_ratio_MAD.npy.gz",
    "rmad_inverse": "_ratio_MAD_inv.npy.gz",
}
SOURCE_LABELS = {
    "HOMO_SAPIENS.tsv": "HOMO SAPIENS",
    "human_logcounts.csv": "HPCA",
}
TISSUE_ORDER = {
    "brain normal": 0,
    "skin cancer": 1,
    "lung normal": 2,
    "breast cancer": 3,
    "ovarian cancer": 4,
    "colon cancer": 5,
    "prostate normal": 6,
}


def source_slug(prefix: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", Path(prefix).name).strip("_")


def read_genes(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def convert_gene_names(genes: list[str], cache_path: Path | None) -> list[str]:
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path and cache_path.is_file() else {}
    result = []
    for gene in genes:
        key = str(gene).strip()
        result.append(str(cache.get(key, cache.get(key.split(".")[0], key))).strip().lower())
    return result


def make_unique(names: Any) -> list[str]:
    counts: dict[str, int] = {}
    result = []
    for raw in names:
        name = str(raw).strip().lower()
        number = counts.get(name, 0)
        result.append(name if number == 0 else f"{name}.{number}")
        counts[name] = number + 1
    return result


def load_expression(
    path: Path,
    genes: list[str],
    max_cells: int,
    seed: int,
    log2p: bool,
) -> np.ndarray:
    """Read only selected genes/cells from an AnnData file, then materialize them."""
    data = ad.read_h5ad(path, backed="r")
    try:
        all_genes = make_unique(data.var_names)
        positions: dict[str, int] = {}
        for index, gene in enumerate(all_genes):
            positions.setdefault(gene, index)
        missing = [gene for gene in genes if gene not in positions]
        if missing:
            raise ValueError(f"{len(missing)} requested genes are missing from {path}: {missing[:5]}")
        columns = np.asarray([positions[gene] for gene in genes], dtype=np.int64)
        if max_cells > 0 and data.n_obs > max_cells:
            rng = np.random.default_rng(seed)
            rows = np.sort(rng.choice(data.n_obs, size=max_cells, replace=False))
        else:
            rows = np.arange(data.n_obs)
        # Backed h5py/HDF5 matrices only allow one fancy-index vector per read;
        # select sampled cells first, then select genes from the in-memory slice.
        X = data.X[rows, :]
        X = X[:, columns]
        if sparse.issparse(X):
            X = X.toarray()
        elif hasattr(X, "to_memory"):
            X = X.to_memory()
        X = np.asarray(X, dtype=np.float32).copy()
    finally:
        data.file.close()
    if log2p:
        X = np.log2(np.maximum(X, 0) + 1.0)
    return X


def compute_rmad(X: np.ndarray, block_size: int) -> np.ndarray:
    """Compute the manuscript pipeline's per-gene median absolute ratio deviation."""
    n_genes = X.shape[1]
    result = np.full((n_genes, n_genes), np.nan, dtype=np.float32)
    eps = 1e-8
    for start in range(0, n_genes, block_size):
        stop = min(start + block_size, n_genes)
        denominators = X[:, start:stop]
        valid = np.abs(denominators) > eps
        for local_index, gene_index in enumerate(range(start, stop)):
            mask = valid[:, local_index]
            if not mask.any():
                continue
            ratios = X[mask, :] / denominators[mask, local_index : local_index + 1]
            medians = np.nanmedian(ratios, axis=0)
            result[:, gene_index] = np.nanmedian(np.abs(ratios - medians), axis=0).astype(np.float32)
    np.fill_diagonal(result, 0)
    return result


def compute_matrix(X: np.ndarray, metric: str, rmad_block_size: int) -> np.ndarray:
    if metric == "correlation":
        return np.corrcoef(X, rowvar=False).astype(np.float32)
    if metric == "covariance":
        return np.cov(X, rowvar=False, ddof=1).astype(np.float32)
    rmad = compute_rmad(X, rmad_block_size)
    if metric == "rmad":
        return rmad
    if metric == "rmad_inverse":
        inverse = np.zeros_like(rmad, dtype=np.float32)
        valid = np.isfinite(rmad) & (rmad > 0)
        inverse[valid] = 1.0 / rmad[valid]
        return inverse
    raise ValueError(f"Unsupported metric: {metric}")


def load_matrix(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        return np.load(handle, allow_pickle=False)


def select_edges(
    matrix: np.ndarray,
    genes: list[str],
    metric: str,
    top_quantile: float,
    min_top_threshold: float,
    bottom_quantile: float,
    max_bottom_threshold: float,
) -> tuple[set[tuple[str, str]], float, float, int]:
    upper = np.triu_indices_from(matrix, k=1)
    values = np.abs(matrix[upper])
    finite = np.isfinite(values)
    nonzero = values[finite & (values != 0)]
    if nonzero.size == 0:
        return set(), float("nan"), float("nan"), 0
    if metric == "rmad":
        quantile = float(np.quantile(nonzero, bottom_quantile))
        threshold = min(max_bottom_threshold, quantile)
        selected = finite & (values > 0) & (values <= threshold)
    else:
        quantile = float(np.quantile(nonzero, top_quantile))
        # Covariance is scale dependent; correlation and inverse RMAD retain the 0.4 floor.
        threshold = quantile if metric == "covariance" else max(min_top_threshold, quantile)
        selected = finite & (values >= threshold)
    edges = {
        tuple(sorted((genes[int(i)], genes[int(j)])))
        for i, j in zip(upper[0][selected], upper[1][selected])
    }
    return edges, quantile, threshold, int(nonzero.size)


def hypergeom_pvalue(overlap: int, universe: int, bulk: int, tissue: int) -> float:
    from scipy.stats import hypergeom

    return float(hypergeom.sf(overlap - 1, universe, bulk, tissue))


def fdr_bh(pvalues: list[float]) -> list[float]:
    indexed = [(i, p) for i, p in enumerate(pvalues) if np.isfinite(p)]
    adjusted = [float("nan")] * len(pvalues)
    indexed.sort(key=lambda item: item[1])
    running = 1.0
    size = len(indexed)
    for reverse_rank, (index, pvalue) in enumerate(reversed(indexed), start=1):
        rank = size - reverse_rank + 1
        running = min(running, pvalue * size / rank)
        adjusted[index] = min(running, 1.0)
    return adjusted


def write_edges(path: Path, edges: set[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gene_a", "gene_b"])
        writer.writerows(sorted(edges))


def summarize_edges(
    *, tissue: str, scrna_relative: str, source_label: str, bulk_prefix: str,
    metric: str, common_genes: int, tissue_candidates: int, bulk_candidates: int,
    tissue_quantile: float, bulk_quantile: float, tissue_threshold: float,
    bulk_threshold: float, universe: int, tissue_edges: set[tuple[str, str]],
    bulk_edges: set[tuple[str, str]],
) -> dict[str, Any]:
    overlap = tissue_edges & bulk_edges
    union = tissue_edges | bulk_edges
    expected = len(tissue_edges) * len(bulk_edges) / universe if universe else float("nan")
    pvalue = hypergeom_pvalue(len(overlap), universe, len(bulk_edges), len(tissue_edges))
    return {
        "tissue": tissue,
        "scrna_h5ad": scrna_relative,
        "bulk_source": source_label,
        "bulk_prefix": bulk_prefix,
        "metric": metric,
        "common_genes": common_genes,
        "universe_pairs": universe,
        "tissue_candidate_nonzero_pairs": tissue_candidates,
        "bulk_candidate_nonzero_pairs": bulk_candidates,
        "tissue_quantile": tissue_quantile,
        "bulk_quantile": bulk_quantile,
        "tissue_threshold": tissue_threshold,
        "bulk_threshold": bulk_threshold,
        "tissue_edges": len(tissue_edges),
        "bulk_edges_same_gene_universe": len(bulk_edges),
        "overlap_edges": len(overlap),
        "union_edges": len(union),
        "jaccard": len(overlap) / len(union) if union else float("nan"),
        "expected_overlap_random": expected,
        "fold_enrichment": len(overlap) / expected if expected else float("nan"),
        "hypergeom_p": pvalue,
        "neg_log10_p": -math.log10(pvalue) if pvalue > 0 else float("inf"),
    }


def workflow_records(package_root: Path) -> list[dict[str, str]]:
    records = []
    for workflow_path in (package_root / "workflows").glob("*.json"):
        config = json.loads(workflow_path.read_text(encoding="utf-8"))
        scrna = config.get("prepared_inputs", {}).get("scrna")
        if not scrna:
            continue
        tissue = str(config.get("name", workflow_path.stem)).replace("_", " ")
        path = (workflow_path.parent / scrna).resolve()
        if not path.is_relative_to(package_root):
            raise ValueError(f"Workflow input escapes package root: {workflow_path} -> {scrna}")
        records.append({
            "tissue": tissue,
            "scrna_path": str(path),
            "scrna_relative": path.relative_to(package_root).as_posix(),
            "workflow_path": str(workflow_path.resolve()),
            "workflow_relative": workflow_path.relative_to(package_root).as_posix(),
        })
    return sorted(records, key=lambda row: (TISSUE_ORDER.get(row["tissue"], 99), row["tissue"]))


def software_version(distribution: str) -> str:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "not-installed"


def run(args: argparse.Namespace) -> int:
    root = args.package_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Package root does not exist: {root}")
    records = workflow_records(root)
    if args.tissues:
        requested = set(args.tissues)
        found = {row["tissue"] for row in records}
        missing = requested - found
        if missing:
            raise ValueError(f"Unknown tissue(s): {', '.join(sorted(missing))}; available: {', '.join(sorted(found))}")
        records = [row for row in records if row["tissue"] in requested]
    elif root == PACKAGE_ROOT.resolve() and len(records) != 7:
        raise ValueError(f"Expected seven manuscript tissue workflow inputs, found {len(records)}")
    if not records:
        raise ValueError("No workflow tissue inputs selected")
    for row in records:
        if not Path(row["scrna_path"]).is_file():
            raise FileNotFoundError(f"Missing prepared scRNA input for {row['tissue']}: {row['scrna_relative']}")

    bulk_sources = []
    cache_path = root / args.gene_name_cache if args.gene_name_cache else None
    for raw_prefix in args.bulk_prefixes:
        prefix_path = Path(raw_prefix)
        if prefix_path.is_absolute():
            raise ValueError("Bulk prefixes must be package-relative, not absolute")
        prefix = (root / prefix_path).resolve()
        if not prefix.is_relative_to(root):
            raise ValueError(f"Bulk prefix escapes package root: {raw_prefix}")
        gene_path = Path(str(prefix) + "_genes.txt")
        if not gene_path.is_file():
            raise FileNotFoundError(f"Missing bulk gene list: {gene_path.relative_to(root).as_posix()}")
        genes = convert_gene_names(read_genes(gene_path), cache_path)
        index = {}
        for i, gene in enumerate(genes):
            index.setdefault(gene, i)
        bulk_sources.append({
            "prefix": prefix,
            "relative_prefix": prefix.relative_to(root).as_posix(),
            "basename": prefix.name,
            "label": SOURCE_LABELS.get(prefix.name, prefix.name),
            "genes": genes,
            "index": index,
        })
    if len(bulk_sources) < 1:
        raise ValueError("Provide at least one --bulk-prefix")

    matrix_paths = {}
    for source in bulk_sources:
        for metric in args.metrics:
            path = Path(str(source["prefix"]) + BULK_SUFFIX[metric])
            if not path.is_file():
                raise FileNotFoundError(f"Missing {metric} matrix: {path.relative_to(root).as_posix()}")
            matrix_paths[(source["basename"], metric)] = path

    print(f"Package: {root}")
    print(f"Tissue inputs: {len(records)} prepared scRNA-seq datasets")
    for row in records:
        print(f"  {row['tissue']}: {row['scrna_relative']}")
    for source in bulk_sources:
        print(f"Bulk network: {source['relative_prefix']} ({len(source['index'])} mapped genes)")
    print(f"Metrics: {', '.join(args.metrics)}; max_cells={args.max_cells}; seed={args.seed}")
    if args.dry_run:
        for (basename, metric), path in matrix_paths.items():
            print(f"  {metric}: {path.relative_to(root).as_posix()} [present]")
        return 0

    output_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, Any]] = []
    common_by_tissue: dict[str, list[str]] = {}
    common_source_genes = set.intersection(*(set(source["index"]) for source in bulk_sources))
    for record in records:
        backed = ad.read_h5ad(record["scrna_path"], backed="r")
        try:
            tissue_genes = make_unique(backed.var_names)
        finally:
            backed.file.close()
        genes = [gene for gene in tissue_genes if gene in common_source_genes]
        if args.max_genes > 0 and len(genes) > args.max_genes:
            genes = sorted(rng.choice(genes, size=args.max_genes, replace=False).tolist())
        if len(genes) < 2:
            raise ValueError(f"Fewer than two common genes for {record['tissue']}")
        common_by_tissue[record["tissue"]] = genes

    # Hold only compact selected edge sets between stages. Each large compressed
    # bulk matrix is decompressed once per metric/source, not once per tissue.
    for metric in args.metrics:
        tissue_results: dict[str, dict[str, Any]] = {}
        for record in records:
            tissue = record["tissue"]
            genes = common_by_tissue[tissue]
            X = load_expression(record["scrna_path"], genes, args.max_cells, args.seed, not args.no_log2p)
            if args.min_expression_fraction > 0:
                keep = np.mean(X > 0, axis=0) >= args.min_expression_fraction
                before = len(genes)
                genes = [gene for gene, include in zip(genes, keep) if include]
                X = X[:, keep]
                print(f"[{tissue}] expression filter: {len(genes)}/{before} genes", flush=True)
            if len(genes) < 2:
                raise ValueError(f"Fewer than two expressed genes for {tissue}")
            print(f"[{tissue}] {X.shape[0]} cells x {X.shape[1]} genes", flush=True)
            tissue_matrix = compute_matrix(X, metric, args.rmad_block_size)
            tissue_edges, tissue_q, tissue_threshold, tissue_candidates = select_edges(
                tissue_matrix, genes, metric, args.top_quantile, args.min_top_threshold,
                args.bottom_quantile, args.max_bottom_threshold,
            )
            tissue_results[tissue] = {
                "record": record,
                "genes": genes,
                "edges": tissue_edges,
                "quantile": tissue_q,
                "threshold": tissue_threshold,
                "candidates": tissue_candidates,
                "bulk": [],
            }
            del X, tissue_matrix

        for source in bulk_sources:
            bulk_matrix = load_matrix(matrix_paths[(source["basename"], metric)])
            if bulk_matrix.shape != (len(source["genes"]), len(source["genes"])):
                raise ValueError(f"Matrix/gene-list dimension mismatch for {source['relative_prefix']} ({metric})")
            for tissue, result in tissue_results.items():
                genes = result["genes"]
                indices = [source["index"][gene] for gene in genes]
                bulk_subset = bulk_matrix[np.ix_(indices, indices)]
                bulk_edges, bulk_q, bulk_threshold, bulk_candidates = select_edges(
                    bulk_subset, genes, metric, args.top_quantile, args.min_top_threshold,
                    args.bottom_quantile, args.max_bottom_threshold,
                )
                prefix = output_dir / f"{tissue}_{metric}_{source_slug(source['basename'])}"
                write_edges(prefix.with_name(prefix.name + "_tissue_edges.csv"), result["edges"])
                write_edges(prefix.with_name(prefix.name + "_bulk_edges_same_genes.csv"), bulk_edges)
                write_edges(prefix.with_name(prefix.name + "_overlap_edges.csv"), result["edges"] & bulk_edges)
                result["bulk"].append((source, bulk_edges, bulk_q, bulk_threshold, bulk_candidates))
                rows.append(summarize_edges(
                    tissue=tissue,
                    scrna_relative=result["record"]["scrna_relative"],
                    source_label=source["label"],
                    bulk_prefix=source["basename"],
                    metric=metric,
                    common_genes=len(genes),
                    tissue_candidates=result["candidates"],
                    bulk_candidates=bulk_candidates,
                    tissue_quantile=result["quantile"],
                    bulk_quantile=bulk_q,
                    tissue_threshold=result["threshold"],
                    bulk_threshold=bulk_threshold,
                    universe=len(genes) * (len(genes) - 1) // 2,
                    tissue_edges=result["edges"],
                    bulk_edges=bulk_edges,
                ))
            del bulk_matrix

        for tissue, result in tissue_results.items():
            if len(result["bulk"]) < 2:
                continue
            union_bulk = set().union(*(item[1] for item in result["bulk"]))
            prefix = output_dir / f"{tissue}_{metric}_Union"
            write_edges(prefix.with_name(prefix.name + "_tissue_edges.csv"), result["edges"])
            write_edges(prefix.with_name(prefix.name + "_bulk_edges_same_genes.csv"), union_bulk)
            write_edges(prefix.with_name(prefix.name + "_overlap_edges.csv"), result["edges"] & union_bulk)
            rows.append(summarize_edges(
                tissue=tissue,
                scrna_relative=result["record"]["scrna_relative"],
                source_label="Union",
                bulk_prefix="+".join(item[0]["basename"] for item in result["bulk"]),
                metric=metric,
                common_genes=len(result["genes"]),
                tissue_candidates=result["candidates"],
                bulk_candidates=sum(item[4] for item in result["bulk"]),
                tissue_quantile=result["quantile"],
                bulk_quantile=float("nan"),
                tissue_threshold=result["threshold"],
                bulk_threshold=float("nan"),
                universe=len(result["genes"]) * (len(result["genes"]) - 1) // 2,
                tissue_edges=result["edges"],
                bulk_edges=union_bulk,
            ))

    for row, fdr in zip(rows, fdr_bh([row["hypergeom_p"] for row in rows])):
        row["hypergeom_fdr_bh"] = fdr
    summary_path = output_dir / "tissue_bulk_network_overlap_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    metadata = {
        "script": Path(__file__).relative_to(PACKAGE_ROOT).as_posix(),
        "command": sys.argv,
        "package_root": ".",
        "parameters": {
            "metrics": args.metrics,
            "max_cells": args.max_cells,
            "max_genes": args.max_genes,
            "min_expression_fraction": args.min_expression_fraction,
            "seed": args.seed,
            "top_quantile": args.top_quantile,
            "min_top_threshold": args.min_top_threshold,
            "bottom_quantile": args.bottom_quantile,
            "max_bottom_threshold": args.max_bottom_threshold,
            "rmad_block_size": args.rmad_block_size,
            "log2p": not args.no_log2p,
        },
        "tissue_inputs": [row["scrna_relative"] for row in records],
        "bulk_inputs": [source["relative_prefix"] for source in bulk_sources],
        "environment": {name: software_version(name) for name in ("anndata", "numpy", "pandas", "scipy")},
        "outputs": ["tissue_bulk_network_overlap_summary.csv", "*_tissue_edges.csv", "*_bulk_edges_same_genes.csv", "*_overlap_edges.csv"],
        "raw_bulk_expression_available": False,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path} ({len(rows)} source and union comparisons)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=PACKAGE_ROOT)
    parser.add_argument("--bulk-prefixes", nargs="+", default=["edges/HOMO_SAPIENS.tsv", "edges/human_logcounts.csv"])
    parser.add_argument("--gene-name-cache", default="core/ensembl_to_gene_name_cache.json")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figure7c_networks"))
    parser.add_argument("--tissues", nargs="+", help="Optional workflow names, e.g. 'colon cancer', for a quick tissue subset")
    parser.add_argument("--metrics", nargs="+", choices=tuple(BULK_SUFFIX), default=["correlation", "covariance", "rmad_inverse"])
    parser.add_argument("--max-cells", type=int, default=50000)
    parser.add_argument("--max-genes", type=int, default=0, help="0 uses all common genes; lower values enable a quick smoke run")
    parser.add_argument("--min-expression-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-quantile", type=float, default=0.95)
    parser.add_argument("--min-top-threshold", type=float, default=0.4)
    parser.add_argument("--bottom-quantile", type=float, default=0.05)
    parser.add_argument("--max-bottom-threshold", type=float, default=0.2)
    parser.add_argument("--rmad-block-size", type=int, default=128)
    parser.add_argument("--no-log2p", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Resolve/check inputs without reading expression/matrix data")
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
