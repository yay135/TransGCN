#!/usr/bin/env python3
"""Call scale-agnostic Xenium marker sets and validate them against scRNA-seq.

Because predicted off-panel values are continuous pseudo-expression scores,
not calibrated counts or log-normalized expression, marker selection uses a
positive-direction Mann-Whitney test and an AUC effect-size threshold. This
avoids back-transforming predictions with expm1 or applying a detection cutoff
to an arbitrary zero point.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import hypergeom, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests

try:
    from .figure7_inputs import PACKAGE_ROOT, resolve_datasets
except ImportError:  # direct execution from the package script directory
    from figure7_inputs import PACKAGE_ROOT, resolve_datasets

ROOT = PACKAGE_ROOT
DEFAULT_OUTPUT_DIR = ROOT / "analyses" / "outputs" / "figure7" / "figure7a"
FDR_CUTOFF = 0.01
MIN_AUC = 0.60
MIN_CELLS_PER_GROUP = 10
N_PCS = 30
N_NEIGHBORS = 15
GENE_BLOCK = 64

def canonicalize(adata: ad.AnnData) -> ad.AnnData:
    adata.var_names = pd.Index(adata.var_names.astype(str).str.upper())
    adata.var_names_make_unique()
    return adata


def dense(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


def normalize_log_counts(matrix) -> sparse.csr_matrix | np.ndarray:
    """Normalize raw counts to 10k per cell and log1p-transform."""
    x = matrix.tocsr().astype(np.float32) if sparse.issparse(matrix) else np.asarray(matrix, dtype=np.float32)
    totals = np.asarray(x.sum(axis=1)).reshape(-1)
    scale = np.divide(1e4, totals, out=np.zeros_like(totals, dtype=np.float32), where=totals > 0)
    if sparse.issparse(x):
        x = sparse.diags(scale) @ x
        x.data = np.log1p(x.data)
        return x.tocsr()
    x *= scale[:, None]
    np.log1p(x, out=x)
    return x


def reference_expression(ref: ad.AnnData):
    if "counts" in ref.layers:
        return normalize_log_counts(ref.layers["counts"])
    # The skin reference has no raw-count layer; its X is already log-normalized.
    return ref.X.tocsr().astype(np.float32) if sparse.issparse(ref.X) else np.asarray(ref.X, dtype=np.float32)


def transfer_cell_labels(ref_x, ref_labels: np.ndarray, query_x, genes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """PCA/kNN label transfer using only genes measured in the original panel."""
    r = dense(ref_x).astype(np.float32, copy=False)
    q = dense(query_x).astype(np.float32, copy=False)
    means = r.mean(axis=0)
    stds = r.std(axis=0)
    keep = np.isfinite(stds) & (stds > 1e-6)
    if keep.sum() < 30:
        raise ValueError(f"Too few variable shared genes for label transfer ({keep.sum()}).")
    r = (r[:, keep] - means[keep]) / stds[keep]
    q = (q[:, keep] - means[keep]) / stds[keep]
    r = np.clip(r, -10, 10)
    q = np.clip(q, -10, 10)
    n_components = min(N_PCS, r.shape[1] - 1, r.shape[0] - 1)
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=0)
    ref_embedding = pca.fit_transform(r)
    query_embedding = pca.transform(q)
    k = min(N_NEIGHBORS, len(ref_labels))
    nn = NearestNeighbors(n_neighbors=k, algorithm="auto", n_jobs=1).fit(ref_embedding)
    neighbor_idx = nn.kneighbors(query_embedding, return_distance=False)
    label_arr = np.asarray(ref_labels, dtype=object)
    predictions = []
    confidence = []
    for ids in neighbor_idx:
        values, counts = np.unique(label_arr[ids], return_counts=True)
        best = np.argmax(counts)
        predictions.append(values[best])
        confidence.append(counts[best] / k)
    return np.asarray(predictions, dtype=str), np.asarray(confidence, dtype=float)


def call_positive_markers(matrix, labels: np.ndarray, genes: list[str], tissue: str) -> dict[str, set[str]]:
    """Call positive markers without assuming a common absolute expression scale.

    A marker must have BH-adjusted p < 0.01 in a one-sided Mann-Whitney test
    and AUC >= 0.60 for the cell type versus all other cells. AUC is the
    probability that a randomly selected in-group value exceeds an out-group
    value, with ties counting as one half.
    """
    labels = np.asarray(labels, dtype=str)
    output: dict[str, set[str]] = {}
    for group in sorted(np.unique(labels)):
        in_group = labels == group
        if in_group.sum() < MIN_CELLS_PER_GROUP or (~in_group).sum() < MIN_CELLS_PER_GROUP:
            continue
        if not genes:
            output[group] = set()
            continue
        pvals = np.ones(len(genes), dtype=float)
        auc_all = np.full(len(genes), np.nan, dtype=float)
        for start in range(0, len(genes), GENE_BLOCK):
            stop = min(start + GENE_BLOCK, len(genes))
            x1 = dense(matrix[in_group, start:stop]).astype(np.float64, copy=False)
            x0 = dense(matrix[~in_group, start:stop]).astype(np.float64, copy=False)
            test = mannwhitneyu(
                x1, x0, axis=0, alternative="greater", method="asymptotic"
            )
            pvals[start:stop] = test.pvalue
            auc_all[start:stop] = test.statistic / (x1.shape[0] * x0.shape[0])
        adjusted = multipletests(pvals, method="fdr_bh")[1]
        selected = (
            (adjusted < FDR_CUTOFF)
            & (auc_all >= MIN_AUC)
            & np.isfinite(adjusted)
            & np.isfinite(auc_all)
        )
        output[group] = {genes[i] for i in np.flatnonzero(selected)}
    return output


def process_dataset(item: dict, output_dir: Path) -> pd.DataFrame:
    tissue = item["tissue"]
    print(f"\n=== {tissue} ===", flush=True)
    ref = canonicalize(ad.read_h5ad(item["reference"]))
    observed = canonicalize(ad.read_h5ad(item["observed"]))
    imputed = canonicalize(ad.read_h5ad(item["imputed"]))

    if item["label"] not in ref.obs:
        raise KeyError(f"Reference is missing label column {item['label']!r}.")
    valid_ref = ref.obs[item["label"]].notna() & ref.obs[item["label"]].astype(str).ne("")
    ref = ref[valid_ref].copy()
    ref_labels = ref.obs[item["label"]].astype(str).to_numpy()

    shared_cells = observed.obs_names.intersection(imputed.obs_names)
    if len(shared_cells) == 0:
        raise ValueError(f"No matched cells between observed and imputed matrices for {tissue}.")
    observed = observed[shared_cells].copy()
    imputed = imputed[shared_cells].copy()

    observed_genes = list(observed.var_names.astype(str))
    imputed_genes = list(imputed.var_names.astype(str))
    ref_genes = list(ref.var_names.astype(str))
    shared = sorted(set(observed_genes).intersection(ref_genes))
    if len(shared) < 30:
        raise ValueError(f"Only {len(shared)} transfer genes overlap in {tissue}.")
    ref_pos = {g: i for i, g in enumerate(ref_genes)}
    obs_pos = {g: i for i, g in enumerate(observed_genes)}
    r_transfer = reference_expression(ref)[:, [ref_pos[g] for g in shared]]
    q_transfer = normalize_log_counts(observed.X[:, [obs_pos[g] for g in shared]])
    transferred, confidence = transfer_cell_labels(r_transfer, ref_labels, q_transfer, shared)
    observed_labels = transferred
    label_by_cell = pd.Series(transferred, index=observed.obs_names)
    imputed_labels = label_by_cell.reindex(imputed.obs_names).to_numpy(dtype=str)
    print(
        f"Matched cells={len(shared_cells):,}; label-transfer genes={len(shared)}; "
        f"cell types={len(np.unique(transferred))}; median kNN vote={np.median(confidence):.2f}",
        flush=True,
    )

    # Reference marker tests use the predicted-gene universe so the overlap
    # denominator contains only genes the imputed spatial matrix can evaluate.
    imputed_gene_set = set(imputed_genes)
    ref_test_genes = sorted(imputed_gene_set.intersection(ref_genes))
    ref_test_pos = [ref_pos[g] for g in ref_test_genes]
    ref_matrix = reference_expression(ref)[:, ref_test_pos]
    ref_markers = call_positive_markers(ref_matrix, ref_labels, ref_test_genes, tissue)

    observed_test_genes = sorted(observed_genes)
    observed_test_pos = [obs_pos[g] for g in observed_test_genes]
    observed_matrix = normalize_log_counts(observed.X[:, observed_test_pos])
    observed_markers = call_positive_markers(observed_matrix, observed_labels, observed_test_genes, tissue)

    imp_pos = {g: i for i, g in enumerate(imputed_genes)}
    imputed_test_genes = sorted(imputed_gene_set)
    imputed_matrix = imputed.X[:, [imp_pos[g] for g in imputed_test_genes]]
    imputed_markers = call_positive_markers(imputed_matrix, imputed_labels, imputed_test_genes, tissue)

    out_dir = output_dir / tissue
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    detail_rows = []
    label_universe = sorted(set(ref_markers) | set(observed_markers) | set(imputed_markers))
    for label in label_universe:
        ref_set = ref_markers.get(label, set())
        observed_set = observed_markers.get(label, set())
        imputed_set = imputed_markers.get(label, set())
        new_genes = imputed_set - observed_set
        supported = new_genes & ref_set
        summary_rows.append(
            {
                "tissue": tissue,
                "cell_type": label,
                "n_scRNA_markers_tested": len(ref_test_genes),
                "n_scRNA_markers": len(ref_set),
                "n_original_spatial_markers": len(observed_set),
                "n_imputed_spatial_markers": len(imputed_set),
                "n_new_spatial_markers": len(new_genes),
                "n_new_markers_testable": len(new_genes.intersection(ref_test_genes)),
                "n_new_markers_overlapping_scRNA": len(supported),
                "overlap_percent_of_new_markers": 100 * len(supported) / len(new_genes) if new_genes else np.nan,
                "overlap_percent_of_scRNA_markers": 100 * len(supported) / len(ref_set) if ref_set else np.nan,
                "n_cells_labeled": int(np.sum(observed_labels == label)),
            }
        )
        for gene in sorted(new_genes):
            detail_rows.append(
                {"tissue": tissue, "cell_type": label, "gene": gene, "also_scRNA_marker": gene in ref_set}
            )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "overlap_by_cell_type.csv", index=False)
    pd.DataFrame(detail_rows).to_csv(out_dir / "new_spatial_markers.csv", index=False)
    reference_rows = [
        {"tissue": tissue, "cell_type": label, "gene": gene}
        for label, genes in ref_markers.items()
        for gene in sorted(genes)
    ]
    pd.DataFrame(reference_rows).to_csv(out_dir / "scrna_reference_markers.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--intermediate-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tissues", nargs="+", choices=("skin_melanoma", "ovarian_cancer", "colorectal_cancer"))
    parser.add_argument("--reuse-existing-results", action="store_true", help="Explicitly reuse complete per-tissue summaries already in output-dir.")
    args = parser.parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    datasets = resolve_datasets(args.reference_dir, args.intermediate_dir, args.tissues)
    missing = [path for item in datasets for path in (item["reference"], item["observed"], item["imputed"]) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Figure 7A input H5AD(s):\n" + "\n".join(map(str, missing)))
    if output_dir.exists() and any(output_dir.iterdir()) and not args.reuse_existing_results:
        raise FileExistsError(f"Figure 7A output directory must be new or empty; pass --reuse-existing-results to resume: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for item in datasets:
        cached_summary = output_dir / item["tissue"] / "overlap_by_cell_type.csv"
        if args.reuse_existing_results and cached_summary.is_file():
            print(f"Using completed results: {cached_summary}", flush=True)
            summaries.append(pd.read_csv(cached_summary))
        else:
            summaries.append(process_dataset(item, output_dir))
    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(output_dir / "overlap_by_cell_type_all_tissues.csv", index=False)
    enrichment = combined.copy()
    enrichment["universe_genes"] = enrichment["n_scRNA_markers_tested"]
    enrichment["scrna_markers"] = enrichment["n_scRNA_markers"]
    enrichment["new_markers_testable"] = enrichment["n_new_markers_testable"]
    enrichment["overlap"] = enrichment["n_new_markers_overlapping_scRNA"]
    enrichment["p_enrichment"] = [
        hypergeom.sf(int(row.overlap) - 1, int(row.universe_genes),
                     int(row.scrna_markers), int(row.new_markers_testable))
        if row.new_markers_testable > 0 else np.nan
        for row in enrichment.itertuples(index=False)
    ]
    enrichment["q_within_tissue"] = np.nan
    enrichment["q_global"] = np.nan
    finite = enrichment["p_enrichment"].notna()
    if finite.any():
        enrichment.loc[finite, "q_global"] = multipletests(
            enrichment.loc[finite, "p_enrichment"], method="fdr_bh"
        )[1]
        for _, indices in enrichment[finite].groupby("tissue").groups.items():
            enrichment.loc[indices, "q_within_tissue"] = multipletests(
                enrichment.loc[indices, "p_enrichment"], method="fdr_bh"
            )[1]
    enrichment["overlap_pct_testable"] = np.where(
        enrichment["new_markers_testable"] > 0,
        100 * enrichment["overlap"] / enrichment["new_markers_testable"],
        np.nan,
    )
    enrichment.to_csv(output_dir / "scrna_marker_overlap_enrichment.csv", index=False)
    print(f"\nSaved comparison tables under {output_dir}", flush=True)


if __name__ == "__main__":
    main()
