"""
Create an .h5ad from an imputed CSV where:
- first column = cell_id
- first row (header) = gene names
- values = expression (imputed)

Also:
- subsample cells and genes
- cell ids must come from a reference .h5ad (adata.obs_names)

This implementation is memory-safe-ish: it reads the CSV in chunks and only keeps
rows for the selected cell IDs, and only reads selected gene columns.

Requires: pandas, numpy, anndata, scipy
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse


def csv_to_h5ad_subsampled(
    csv_path: str | Path,
    ref_h5ad_path: str | Path,
    out_h5ad_path: str | Path = None,
    n_cells: int = 50_000,
    n_genes: int = 2_000,
    seed: int = 0,
    sep: str = ",",
    chunksize: int = 50_000,
    dtype=np.float32,
    cell_id_col: Optional[str] = None,  # if None, uses first column name
    gene_allowlist: Optional[Sequence[str]] = None,  # optional restrict genes
    make_sparse: bool = False,  # imputed is often dense; set True only if it is sparse-ish
) -> None:
    csv_path = Path(csv_path)
    ref_h5ad_path = Path(ref_h5ad_path)
    if not out_h5ad_path is None:
        out_h5ad_path = Path(out_h5ad_path)

    rng = np.random.default_rng(seed)

    # ---- 1) Load reference cell IDs from h5ad ----
    ref = ad.read_h5ad(ref_h5ad_path)
    ref_cell_ids = ref.obs_names.astype(str).to_numpy()
    ref_cell_set = set(ref_cell_ids.tolist())

    # ---- 2) Read CSV header to get column names ----
    header = pd.read_csv(csv_path, sep=sep, nrows=0)
    cols = list(header.columns)

    if len(cols) < 2:
        raise ValueError("CSV must have at least 2 columns: cell_id + >=1 gene column.")

    if cell_id_col is None:
        cell_id_col = cols[0]
    if cell_id_col not in cols:
        raise ValueError(f"cell_id_col='{cell_id_col}' not found in CSV header.")

    all_genes = [c for c in cols if c != cell_id_col]

    # Optional gene allowlist (e.g., HVGs)
    if gene_allowlist is not None:
        gene_allowset = set(map(str, gene_allowlist))
        all_genes = [g for g in all_genes if g in gene_allowset]

    if len(all_genes) == 0:
        raise ValueError("No gene columns found after applying gene_allowlist.")

    # ---- 3) Sample genes ----
    n_genes_eff = min(n_genes, len(all_genes))
    genes_sel = rng.choice(np.array(all_genes, dtype=object), size=n_genes_eff, replace=False)
    genes_sel = genes_sel.tolist()

    usecols = [cell_id_col] + genes_sel

    # ---- 4) Stream CSV in chunks, keep only rows with cell_id in reference ----
    kept_cell_ids: list[str] = []
    blocks: list[np.ndarray] = []

    # We will stop once we have enough eligible cells (then subsample if needed)
    for chunk in pd.read_csv(csv_path, sep=sep, usecols=usecols, chunksize=chunksize):
        # normalize cell ids
        chunk[cell_id_col] = chunk[cell_id_col].astype(str)

        # filter by reference ids
        m = chunk[cell_id_col].isin(ref_cell_set)
        if not m.any():
            continue

        sub = chunk.loc[m]

        kept_cell_ids.extend(sub[cell_id_col].tolist())
        blocks.append(sub[genes_sel].to_numpy(dtype=dtype, copy=False))

        if len(kept_cell_ids) >= n_cells:
            break

    if len(kept_cell_ids) == 0:
        raise ValueError("No overlapping cell IDs found between CSV and reference h5ad.")

    # ---- 5) If we got more than n_cells, subsample cells uniformly ----
    X = np.vstack(blocks)
    kept_cell_ids = np.array(kept_cell_ids, dtype=object)

    if X.shape[0] > n_cells:
        idx = rng.choice(X.shape[0], size=n_cells, replace=False)
        idx.sort()
        X = X[idx]
        kept_cell_ids = kept_cell_ids[idx]

    # ---- 6) Build AnnData and write ----
    if make_sparse:
        # only sensible if many zeros; otherwise dense is better
        X_out = sparse.csr_matrix(X)
    else:
        X_out = X  # dense numpy
        
    obs = ref.obs.loc[kept_cell_ids].copy()
    assert (obs.index.to_numpy() == kept_cell_ids).all()

    adata = ad.AnnData(
        X=X_out,
        obs=obs,
        var=pd.DataFrame(index=pd.Index(np.array(genes_sel, dtype=object), name="gene")),
    )

    # Optional: record provenance
    adata.uns["source_csv"] = str(csv_path)
    adata.uns["ref_h5ad_for_cell_ids"] = str(ref_h5ad_path)
    adata.uns["subsample_n_cells"] = int(adata.n_obs)
    adata.uns["subsample_n_genes"] = int(adata.n_vars)
    adata.uns["seed"] = int(seed)

    if out_h5ad_path:
        out_h5ad_path.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(out_h5ad_path)
        print(f"Wrote: {out_h5ad_path}  (cells={adata.n_obs}, genes={adata.n_vars})")
    else:
        return adata


if __name__ == "__main__":
    csvs = ["results_tangram/X_pred_hvgs_tangram.csv",
            "results_stplus/X_pred_hvgs_stplus.csv", 
            "results_spage_mnn/X_pred_hvgs_mnn.csv", 
            "results_seurat/X_pred_hvgs_seurat.csv",
            "results_graphst/X_pred_hvgs_graphst.csv"]
    refs = ["Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad"]
    outs = ["results_tangram/X_pred_hvgs_tangram.csv.conformed.h5ad",
            "results_stplus/X_pred_hvgs_stplus.csv.conformed.h5ad",
            "results_spage_mnn/X_pred_hvgs_mnn.csv.conformed.h5ad",
            "results_seurat/X_pred_hvgs_seurat.csv.conformed.h5ad",
            "results_graphst/X_pred_hvgs_graphst.csv.conformed.h5ad"]
    for i in range(len(csvs)):
            
        print(f"Processing {csvs[i]} -> {outs[i]}")
    
        # Example:
        csv_to_h5ad_subsampled(
            csv_path=csvs[i],
            ref_h5ad_path=refs[0],
            out_h5ad_path=outs[i],
            n_cells=10_000,
            n_genes=1_000,
            seed=0,
            sep=",",
            chunksize=50_000,
            dtype=np.float32,
            cell_id_col=None,          # uses first column
            gene_allowlist=None,       # or provide a list of genes to restrict to
            make_sparse=False,
        )
