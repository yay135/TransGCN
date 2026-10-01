#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import spearmanr, pearsonr
import torch
from GraphST import GraphST

# from GraphST.preprocess import filter_with_overlap_gene
from tqdm import tqdm
import anndata as ad
from typing import List, Tuple
from benchmark_stplus import intersect
from spatial_compat import drop_invalid_spatial_rows

OUT_DIR = "results_graphst"


import numpy as np
import scanpy as sc
from scipy import sparse


def convert_to_numpy_array_if_sparse(matrix):
    """
    Converts a scipy.sparse.csr_matrix to a numpy.ndarray if the input is a CSR matrix.
    Otherwise, it returns the input as is.

    Args:
        matrix: The input matrix, which can be a numpy.ndarray or a scipy.sparse.csr_matrix.

    Returns:
        A numpy.ndarray representation of the input matrix.
    """
    if sparse.issparse(matrix):
        return matrix.toarray()
    else:
        return matrix


def ensure_common_genes(
    ad_sc: ad.AnnData, ad_sp_fit: ad.AnnData
) -> Tuple[ad.AnnData, ad.AnnData, List[str]]:
    common = intersect(list(ad_sc.var_names), list(ad_sp_fit.var_names))
    if len(common) < 200:
        raise ValueError(
            f"Very few common genes between sc ({ad_sc.n_vars}) and spatial-fit ({ad_sp_fit.n_vars}): {len(common)}"
        )
    ad_sc_c = ad_sc[:, common].copy()
    ad_sp_c = ad_sp_fit[:, common].copy()
    return ad_sc_c, ad_sp_c, common


def safe_preprocess(adata, target_top_genes=3000, min_cells=3, min_counts=1, seed=0):
    """select HVGs with robust fallbacks (no seurat_v3 crashes)."""
    # basic filtering to avoid zero-variance / pathological genes
    sc.pp.filter_genes(adata, min_cells=min_cells)  # drop very rare genes
    sc.pp.filter_genes(adata, min_counts=min_counts)  # and 0-count genes

    n_top = target_top_genes

    # try seurat_v3; if it fails, fall back to seurat -> cell_ranger -> pearson_residuals
    tried = []
    for flavor, kwargs in [
        ("seurat_v3", dict()),
        ("seurat", dict(n_bins=20)),
        ("cell_ranger", dict()),
        (
            "pearson_residuals",
            dict(theta=100.0),
        ),  # requires raw counts normally, but OK after log1p if just ranking
    ]:
        try:
            sc.pp.highly_variable_genes(
                adata, flavor=flavor, n_top_genes=n_top, **kwargs
            )
            if (
                "highly_variable" in adata.var
                and adata.var["highly_variable"].sum() > 0
            ):
                # subset to HVGs (GraphST expects some HVG reduction)
                adata._inplace_subset_var(adata.var["highly_variable"].values)
                return flavor
        except Exception as e:
            tried.append((flavor, str(e)))
            continue

    # Final fallback: keep as-is (no HVG subsetting), but don’t crash
    return f"fallback_no_hvg (attempts: {tried})"


def as_dense(X):
    return X.A if sparse.issparse(X) else X


def select_target_genes(overlap_genes, mask_ratio=0.2, seed=0):
    """
    Choose a subset of overlap_genes to mask/evaluate.

    Args:
        overlap_genes (List[str]): genes present in both ST and scRNA after preprocessing.
        mask_ratio (float): fraction of overlap_genes to select (0 < mask_ratio <= 1).
        seed (int): RNG seed.

    Returns:
        List[str]: selected target genes.
    """
    if not (0 < mask_ratio <= 1.0):
        raise ValueError("mask_ratio must be in (0, 1].")
    n = len(overlap_genes)
    k = max(1, int(round(mask_ratio * n)))
    rng = np.random.default_rng(seed)
    return list(rng.choice(overlap_genes, size=k, replace=False))


import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix


def construct_interaction_knn(adata, n_neighbors=30, metric="euclidean"):
    """
    Build a sparse kNN graph from adata.obsm['spatial'] and store:
      - adata.obsm['adj']            : csr_matrix (n x n), symmetric float32 weights
      - adata.obsm['graph_neigh']    : (n, k) int neighbor indices
      - adata.obsm['distance_matrix']: (n, k) float32 neighbor distances
      - adata.obsp['connectivities'] : same as adj (csr)
      - adata.obsp['distances']      : csr of neighbor distances
    """
    # 0) coords
    if "spatial" not in adata.obsm:
        # adapt these column names to whatever you use
        adata.obsm["spatial"] = adata.obs[["x_coord", "y_coord"]].to_numpy(
            dtype=np.float32
        )

    pos = np.asarray(adata.obsm["spatial"], dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] < 2:
        raise ValueError("obsm['spatial'] must be (n,2) coordinates")

    # 1) kNN
    k = int(n_neighbors)
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric)
    nn.fit(pos)
    dists, idx = nn.kneighbors(pos)  # shapes: (n, k+1)

    # drop self
    dists, idx = dists[:, 1:], idx[:, 1:]  # shapes: (n, k)

    # 2) build sparse rows
    n = pos.shape[0]
    indptr = np.arange(0, n * k + 1, k, dtype=np.int64)
    indices = idx.ravel().astype(np.int64)
    distances_flat = dists.ravel().astype(np.float32)

    # RBF-style weights
    sigma = float(np.median(dists) + 1e-8)
    weights_flat = np.exp(-dists / sigma).ravel().astype(np.float32)

    A = csr_matrix((weights_flat, indices, indptr), shape=(n, n), dtype=np.float32)

    # 3) make symmetric (undirected)
    A = A.maximum(A.T)

    # 4) store where GraphST expects to find things
    adata.obsm["graph_neigh"] = idx  # (n,k) int
    adata.obsm["distance_matrix"] = dists.astype(np.float32)
    adata.obsm["adj"] = A  # <— GraphST.GraphST() reads this
    adata.obsp["connectivities"] = A
    adata.obsp["distances"] = csr_matrix(
        (distances_flat, indices, indptr), shape=(n, n), dtype=np.float32
    )


def construct_interaction_knn_dense_neigh(
    adata, n_neighbors=30, metric="euclidean", max_dense_n=20000
):
    """
    Build kNN graph from adata.obsm['spatial'] and store:
      - adata.obsm['adj']            : csr (n x n), symmetric float32 weights
      - adata.obsm['graph_neigh']    : **dense (n x n) float32** weights (what GraphST.__init__ expects)
      - adata.obsm['distance_matrix']: (n, k) float32 neighbor distances (optional)
      - adata.obsp['connectivities'] : csr adjacency (same as 'adj')
      - adata.obsp['distances']      : csr of neighbor distances
    """
    if "spatial" not in adata.obsm:
        adata.obsm["spatial"] = adata.obs[["x_coord", "y_coord"]].to_numpy(
            dtype=np.float32
        )

    pos = np.asarray(adata.obsm["spatial"], dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] < 2:
        raise ValueError("obsm['spatial'] must be (n,2) coordinates")

    n = pos.shape[0]
    k = int(n_neighbors)

    # kNN
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric)
    nn.fit(pos)
    dists, idx = nn.kneighbors(pos)  # (n, k+1)

    # drop self
    dists, idx = dists[:, 1:], idx[:, 1:]  # (n, k)

    # sparse adjacency with RBF-ish weights
    sigma = float(np.median(dists) + 1e-8)
    weights = np.exp(-dists / sigma).astype(np.float32)  # (n, k)

    indptr = np.arange(0, n * k + 1, k, dtype=np.int64)
    indices = idx.ravel().astype(np.int64)
    data = weights.ravel().astype(np.float32)

    A = csr_matrix((data, indices, indptr), shape=(n, n), dtype=np.float32)
    A = A.maximum(A.T)  # symmetrize

    # store sparse views (Scanpy-style)
    adata.obsm["adj"] = A
    adata.obsp["connectivities"] = A
    adata.obsm["distance_matrix"] = dists.astype(np.float32)
    adata.obsp["distances"] = csr_matrix(
        (dists.ravel().astype(np.float32), indices, indptr),
        shape=(n, n),
        dtype=np.float32,
    )

    # IMPORTANT: GraphST.GraphST.__init__ expects a **dense (n x n)** here
    if n > max_dense_n:
        raise MemoryError(
            f"Tile of size n={n} > max_dense_n={max_dense_n}. "
            f"Reduce tile size (max_spots) to keep dense (n×n) feasible."
        )
    adata.obsm["graph_neigh"] = convert_to_numpy_array_if_sparse(A).astype(np.float32)


GraphST.construct_interaction = construct_interaction_knn


def evaluate_per_gene(X_true, X_pred, gene_names):
    stats = []
    for j, g in enumerate(gene_names):
        yt = X_true[:, j]
        yp = X_pred[:, j]
        if np.std(yt) == 0 or np.std(yp) == 0:
            sp = np.nan
            pr = np.nan
        else:
            sp = spearmanr(yt, yp, nan_policy="omit").statistic
            pr = pearsonr(yt, yp)[0]
        mse = float(np.mean((yp - yt) ** 2))
        stats.append((g, sp, pr, mse))
    return pd.DataFrame(stats, columns=["gene", "spearman", "pearson", "mse"])


# --- add to your script ---

import numpy as np
import pandas as pd
from anndata import AnnData


def split_into_tiles(ad_sp, max_spots=15000, overlap_frac=0.05):
    """Grid-tiling by x,y so each tile has <= max_spots (roughly).
    Returns list of (tile_key, indexer) where indexer is np.array of obs indices."""
    xy = ad_sp.obsm["spatial"]
    x, y = xy[:, 0], xy[:, 1]

    # decide grid resolution from density
    n = ad_sp.n_obs
    # heuristic: ~ceil(sqrt(n/max_spots)) bins per axis
    bins_per_axis = max(1, int(np.ceil(np.sqrt(n / max_spots))))
    x_edges = np.linspace(x.min(), x.max(), bins_per_axis + 1)
    y_edges = np.linspace(y.min(), y.max(), bins_per_axis + 1)

    tiles = []
    for i in range(bins_per_axis):
        for j in range(bins_per_axis):
            # add overlap margins
            xm0, xm1 = x_edges[i], x_edges[i + 1]
            ym0, ym1 = y_edges[j], y_edges[j + 1]
            dx = (xm1 - xm0) * overlap_frac
            dy = (ym1 - ym0) * overlap_frac
            mask = (x >= xm0 - dx) & (x < xm1 + dx) & (y >= ym0 - dy) & (y < ym1 + dy)
            idx = np.where(mask)[0]
            if idx.size == 0:
                continue
            tiles.append((f"{i}_{j}", idx))
    return tiles


def run_graphst_on_tile(
    ad_sp_tile,
    ad_sc_proc,
    target_genes,
    n_neighbors=30,
    epochs=800,
    device="auto",
    seed=0,
    which_tile=None,
):
    

    # 3) build kNN interaction (no dense NxN)
    construct_interaction_knn_dense_neigh(ad_sp_tile, n_neighbors=n_neighbors)

    # 4) contrastive labels
    GraphST.add_contrastive_label(ad_sp_tile)

    ad_sp_t, ad_sc_t = ad_sp_tile.copy(), ad_sc_proc.copy()
    ad_sp_t = ad_sp_t[:, [g for g in ad_sp_t.var_names if g not in target_genes]].copy()
    
    tg = [str(t) for t in target_genes]  # keep order if you want

    # --- ALIGN FOR TRAINING ---
    sp_genes = ad_sp_t.var_names.to_numpy()
    sc_genes = ad_sc_t.var_names.to_numpy()

    common = np.intersect1d(sp_genes, sc_genes)
    if common.size == 0:
        raise ValueError("No overlapping genes between ad_sp_tile and ad_sc_proc.")

    # IMPORTANT: subset BOTH to the SAME genes in the SAME order
    ad_sp_t = ad_sp_t[:, common].copy()
    ad_sc_t = ad_sc_t[:, common].copy()

    # Also restrict targets to those actually present after alignment
    # tg = [g for g in tg if g in common]
    # if len(tg) == 0:
    #     return (
    #         ad_sp_t.obs_names.to_numpy(),
    #         np.zeros((ad_sp_t.n_obs, 0), dtype=np.float32),
    #         np.zeros((ad_sp_t.n_obs, 0), dtype=np.float32),
    #         tg,
    #     )


    # train
    dev = torch.device(
        "cuda" if (device == "auto" and torch.cuda.is_available()) else device
    )
    

    model = GraphST.GraphST(
        ad_sp_t,
        ad_sc_t,
        epochs=epochs,
        random_seed=seed,
        device=dev,
        deconvolution=True,
    )
    ad_sp_t, ad_sc_t = model.train_map()

    if which_tile:
        print(f"processed {which_tile}.")

    # project
    map_mtx = csr_matrix(ad_sp_t.obsm["map_matrix"])  # (spots_t x cells)
    
    # build sc matrix for tg in this tile
    gi = {g: i for i, g in enumerate(ad_sc_proc.var_names)}
    tg_idx_sc = np.array([gi[g] if g in gi else -1 for g in tg], dtype=int)
    X_sc = ad_sc_proc.X
    if sparse.issparse(X_sc):
        X_sc = convert_to_numpy_array_if_sparse(X_sc)

    X_sc_tg = np.zeros((X_sc.shape[0], len(tg)), dtype=np.float32)
    for idx_tg, idx in enumerate(tg_idx_sc):
        if idx != -1:
            X_sc_tg[:, idx_tg] = X_sc[:, idx]
        else:
            X_sc_tg[:, idx_tg] = 0.0  # missing gene → all-zero

    if sparse.issparse(map_mtx):
        X_pred = convert_to_numpy_array_if_sparse((map_mtx @ X_sc_tg))
    else:
        X_pred = map_mtx.dot(X_sc_tg)
    
    # truth (GraphST-preprocessed space of this tile)
    gj = {g: i for i, g in enumerate(ad_sp_tile.var_names)}
    tg_idx_sp = np.array([gj[g] if g in gj else -1 for g in tg], dtype=int)
    X_sp = ad_sp_tile.X
    if sparse.issparse(X_sp):
        X_sp = convert_to_numpy_array_if_sparse(X_sp)

    X_true = np.zeros_like(X_pred) 
    for idx_tg, idx in enumerate(tg_idx_sp):
        if idx == -1:
            X_true[:, idx_tg] = 0.0
        else:
            X_true[:, idx_tg] = X_sp[:, idx]

    # X_true = X_sp[:, tg_idx_sp]

    # return in the order of ad_sp_t.obs_names (tile’s spots)
    return ad_sp_t.obs_names.to_numpy(), X_pred, X_true, tg

def tile_and_stitch(
    ad_sp_full,
    ad_sc,
    mask_ratio=0.2,
    max_spots=15000,
    overlap_frac=0.05,
    n_neighbors=30,
    epochs=800,
    device="auto",
    seed=0,
    out_dir="results_graphst",
    hvg_file=None,
    n_hvgs=0,
):
    os.makedirs(out_dir, exist_ok=True)
    
    if n_hvgs > 0:
        print(f"Selecting top {n_hvgs} HVGs from scRNA-seq data.")
        sc.pp.highly_variable_genes(ad_sc, n_top_genes=n_hvgs, flavor="seurat_v3", inplace=True)
        hvgs = ad_sc.var_names[ad_sc.var['highly_variable']].tolist()
    else:
        hvgs = []
        
        
    if hvg_file is not None:
        if len(hvgs) > 0:
            print("Warning: both n_hvgs and hvg_file provided; using hvg_file.")
        print(f"Loading HVGs from file: {hvg_file}")
        hvgs = ad.read_h5ad(hvg_file).var_names.tolist()
        
    print("Number of HVGs for prediction:", len(hvgs))

    # preprocess sc once globally
    ad_sc_proc = ad_sc.copy()
    safe_preprocess(
        ad_sc_proc,
        target_top_genes=ad_sc_proc.n_vars,
        min_cells=3,
        min_counts=1,
        seed=seed,
    )

    # pick global targets from global overlap (so metrics are comparable across tiles)
    ad_sp_tmp = ad_sp_full.copy()
    ad_sc_tmp = ad_sc_proc.copy()
    
    safe_preprocess(
        ad_sp_tmp,
        target_top_genes=ad_sp_tmp.n_vars,
        min_cells=3,
        min_counts=1,
        seed=seed,
    )
    
    ad_sp_tmp_common, ad_sc_tmp_common, overlap_genes = ensure_common_genes(
        ad_sp_tmp, ad_sc_tmp
    )
    
    rng = np.random.default_rng(seed)
    k = max(1, int(round(mask_ratio * len(overlap_genes))))

    target_genes = list(rng.choice(overlap_genes, size=k, replace=False))
    print(f"Total target genes for evaluation: {len(target_genes)}")
    # split into tiles
    tiles = split_into_tiles(ad_sp_tmp, max_spots=max_spots, overlap_frac=overlap_frac)
    # storage for stitched outputs
    spot_index = pd.Index(ad_sp_tmp.obs_names)
    pred_accum = None
    true_accum = None
    which_tile = 0
    
    pred_accum_hvg = None

    for tname, tidx in tiles:
        ad_sp_tile_common = ad_sp_tmp_common[tidx].copy()
        ad_sp_tile = ad_sp_tmp[tidx].copy()
        
        if len(hvgs) > 0:
        
            # predict highly variable genes 
            idx_names, X_pred_t, X_true_t, tg_t = run_graphst_on_tile(
                ad_sp_tile,
                ad_sc_tmp,
                hvgs,
                n_neighbors=n_neighbors,
                epochs=epochs,
                device=device,
                seed=seed,
                which_tile=which_tile,
            )
            
            if len(tg_t) > 0:

                # initialize global matrices lazily when we know tg order
                if pred_accum_hvg is None:
                    pred_accum_hvg = pd.DataFrame(0.0, index=spot_index, columns=tg_t, dtype=np.float32)

                # write into global frames
                pred_accum_hvg.loc[idx_names, :] = X_pred_t

                which_tile += 1
                print(f"total tiles for hvgs: {which_tile}/{len(tiles)}")
        
        
        idx_names, X_pred_t, X_true_t, tg_t = run_graphst_on_tile(
            ad_sp_tile_common,
            ad_sc_tmp_common,
            target_genes,
            n_neighbors=n_neighbors,
            epochs=epochs,
            device=device,
            seed=seed,
            which_tile=which_tile,
        )

        if len(tg_t) > 0:

            # initialize global matrices lazily when we know tg order
            if pred_accum is None:
                pred_accum = pd.DataFrame(0.0, index=spot_index, columns=tg_t, dtype=np.float32)
            
            if true_accum is None:
                true_accum = pd.DataFrame(
                    np.nan, index=spot_index, columns=tg_t, dtype=np.float32
                )

            # write into global frames
            pred_accum.loc[idx_names, :] = X_pred_t
            true_accum.loc[idx_names, :] = X_true_t

            # optional: save per-tile outputs
            # pred_accum.loc[idx_names, :].to_csv(
            #     os.path.join(out_dir, f"X_pred_tile_{tname}.csv")
            # )

            which_tile += 1
            print(f"total tiles: {which_tile}/{len(tiles)}")
        

    # save stitched
    pred_accum.to_csv(os.path.join(out_dir, "X_pred_masked_graphst.csv"))
    true_accum.to_csv(os.path.join(out_dir, "X_true_masked_graphst.csv"))
    
    if pred_accum_hvg is not None:
        pred_accum_hvg.to_csv(os.path.join(out_dir, "pred_hvgs_graphst.csv"))

    # basic metrics
    from scipy.stats import spearmanr, pearsonr

    rows = []
    for g in tg_t:
        yt = true_accum[g].to_numpy()
        yp = pred_accum[g].to_numpy()
        m = ~np.isnan(yt)
        if m.sum() < 3 or np.std(yt[m]) == 0 or np.std(yp[m]) == 0:
            sp = np.nan
            pr = np.nan
        else:
            sp = spearmanr(yt[m], yp[m]).statistic
            pr = pearsonr(yt[m], yp[m])[0]
        mse = np.nanmean((yp[m] - yt[m]) ** 2)
        rows.append((g, sp, pr, mse))
    pd.DataFrame(rows, columns=["gene", "spearman", "pearson", "mse"]).to_csv(
        os.path.join(out_dir, "graphst_metrics.csv"), index=False
    )
    print(f"Saved stitched outputs in {out_dir}/")


def ensure_csr_float32(adata):
    if sparse.issparse(adata.X):
        adata.X = adata.X.tocsr().astype(np.float32)
    else:
        # convert dense to sparse if it’s big
        adata.X = sparse.csr_matrix(adata.X.astype(np.float32))


def normalize_inplace(adata):
    sc.pp.normalize_total(adata, target_sum=1e4, inplace=True)
    sc.pp.log1p(adata)  # preserves sparsity
    ensure_csr_float32(adata)


def main():
    ap = argparse.ArgumentParser(
        description="Benchmark GraphST for Xenium gene imputation"
    )
    ap.add_argument(
        "--st_h5ad",
        required=True,
        help="Path to ST/Xenium AnnData (.h5ad) with obsm['spatial']",
    )
    ap.add_argument("--sc_h5ad", required=True, help="Path to scRNA AnnData (.h5ad)")
    ap.add_argument(
        "--epochs", type=int, default=1200, help="GraphST epochs (default: 1200)"
    )
    ap.add_argument("--device", default="auto", help="'cpu', 'cuda', or 'auto'")
    ap.add_argument(
        "--mask_ratio",
        type=float,
        default=0.2,
        help="Fraction of overlap genes to evaluate (0-1]",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--save_anndata",
        action="store_true",
        help="Save ST AnnData with predictions in layers['graphst_pred']",
    )

    ap.add_argument(
        "--tile_size",
        type=int,
        default=5000,
        help="custom tile size to control memory consumption",
    )

    ap.add_argument("--pre_normalized_sc", action="store_true")
    ap.add_argument("--pre_normalized_st", action="store_true")
    ap.add_argument("--n_highly_variable", default=-1, type=int)
    ap.add_argument("--n_hvgs", default=-1, type=int, help="number of highly variable genes to predict")
    ap.add_argument("--hvg_file",default=None, type=str, help="file with highly variable genes to use")
    ap.add_argument("--out_dir", default=OUT_DIR, help="Output directory for benchmark files")

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1) Load
    ad_sp = sc.read_h5ad(args.st_h5ad)
    ad_sp, _ = drop_invalid_spatial_rows(ad_sp, label=args.st_h5ad)
    ad_sp.var_names = ad_sp.var_names.str.lower()
    ad_sc = sc.read_h5ad(args.sc_h5ad)
    ad_sc, _ = drop_invalid_spatial_rows(ad_sc, label=args.sc_h5ad)
    ad_sc.var_names = ad_sc.var_names.str.lower()

    if args.n_highly_variable > 0:
        sc.pp.highly_variable_genes(
            ad_sp,
            n_top_genes=args.n_highly_variable,
            flavor="seurat_v3",
            subset=True,
            inplace=True,
        )

    _, unique_idx = np.unique(ad_sc.var_names, return_index=True)
    ad_sc = ad_sc[:, np.sort(unique_idx)].copy()

    sampled_obs_indices_frac = ad_sp.obs.sample(n=min(10000, ad_sp.n_obs)).index
    ad_sp = ad_sp[sampled_obs_indices_frac]

    if args.pre_normalized_sc:
        pass
    else:
        normalize_inplace(ad_sc)

    if args.pre_normalized_st:
        pass
    else:
        normalize_inplace(ad_sp)

    tile_and_stitch(
        ad_sp_full=ad_sp,
        ad_sc=ad_sc,
        mask_ratio=args.mask_ratio,
        max_spots=args.tile_size,  # tune: 10k–20k works well
        overlap_frac=0.05,  # small overlap to reduce edge effects
        n_neighbors=30,
        epochs=1000,  # you can raise if tiles are small and GPU available
        device=args.device,
        seed=args.seed,
        out_dir=args.out_dir,
        n_hvgs=args.n_hvgs,
        hvg_file=args.hvg_file,
    )


if __name__ == "__main__":
    main()
