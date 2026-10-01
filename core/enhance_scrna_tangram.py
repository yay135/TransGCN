#!/usr/bin/env python3
"""Infer scRNA-seq cell coordinates with Tangram and save an enhanced h5ad."""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import tangram as tg

from spatial_compat import ensure_spatial_format

try:
    ad.settings.allow_write_nullable_strings = True
except AttributeError:
    pass


def ensure_csr_float32(adata):
    if adata.X is None:
        for layer_name in ("counts", "logcounts", "data"):
            if layer_name in adata.layers:
                print(f"using layer '{layer_name}' as X", flush=True)
                adata.X = adata.layers[layer_name]
                break
    if adata.X is None:
        raise ValueError("AnnData has no X matrix and no usable counts/logcounts/data layer.")
    if sp.issparse(adata.X):
        adata.X = adata.X.tocsr().astype(np.float32)
    else:
        adata.X = sp.csr_matrix(np.asarray(adata.X, dtype=np.float32))


def normalize_if_needed(adata):
    ensure_csr_float32(adata)
    sc.pp.normalize_total(adata, target_sum=1e4, inplace=True)
    sc.pp.log1p(adata)
    ensure_csr_float32(adata)


def subset_obs(adata, max_cells: int, seed: int):
    if max_cells <= 0 or adata.n_obs <= max_cells:
        return adata.copy()
    rng = np.random.default_rng(seed)
    idx = rng.choice(adata.n_obs, size=max_cells, replace=False)
    return adata[idx, :].copy()


def dense_map_x(mapping):
    x = mapping.X
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)


def main():
    p = argparse.ArgumentParser(description="Add Tangram-inferred spatial coordinates to scRNA h5ad.")
    p.add_argument("--scrna_h5ad", required=True)
    p.add_argument("--spatial_h5ad", required=True, help="Visium/Xenium h5ad with obsm['spatial'].")
    p.add_argument("--out_h5ad", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--n_hvgs", type=int, default=600)
    p.add_argument("--max_sc_cells", type=int, default=10000, help="Use <=0 for full scRNA, but full brain is very large.")
    p.add_argument("--max_spots", type=int, default=0, help="Optional spatial subsample for local testing.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pre_normalized_sc", action="store_true")
    p.add_argument("--pre_normalized_sp", action="store_true")
    args = p.parse_args()

    out = Path(args.out_h5ad)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"reading scRNA: {args.scrna_h5ad}", flush=True)
    ad_sc = ad.read_h5ad(args.scrna_h5ad)
    print(f"reading spatial: {args.spatial_h5ad}", flush=True)
    ad_sp = ad.read_h5ad(args.spatial_h5ad)
    ensure_spatial_format(ad_sp, label=args.spatial_h5ad)

    ad_sc.var_names = ad_sc.var_names.astype(str).str.lower()
    ad_sp.var_names = ad_sp.var_names.astype(str).str.lower()
    ad_sc.var_names_make_unique()
    ad_sp.var_names_make_unique()

    ad_sc = subset_obs(ad_sc, args.max_sc_cells, args.seed)
    ad_sp = subset_obs(ad_sp, args.max_spots, args.seed + 1)

    if not args.pre_normalized_sc:
        normalize_if_needed(ad_sc)
    else:
        ensure_csr_float32(ad_sc)
    if not args.pre_normalized_sp:
        normalize_if_needed(ad_sp)
    else:
        ensure_csr_float32(ad_sp)

    if args.n_hvgs > 0 and ad_sc.n_vars > args.n_hvgs:
        sc.pp.highly_variable_genes(ad_sc, flavor="seurat", n_top_genes=args.n_hvgs)
        hvg = ad_sc.var_names[ad_sc.var["highly_variable"]]
        ad_sc_fit = ad_sc[:, hvg].copy()
    else:
        ad_sc_fit = ad_sc.copy()

    common = ad_sc_fit.var_names.intersection(ad_sp.var_names)
    if len(common) < 10:
        raise ValueError(f"Too few common genes for Tangram mapping: {len(common)}")
    print(f"Tangram common genes: {len(common)}; sc cells: {ad_sc.n_obs}; spatial rows: {ad_sp.n_obs}", flush=True)

    ad_sc_fit = ad_sc_fit[:, common].copy()
    ad_sp_fit = ad_sp[:, common].copy()
    tg.pp_adatas(ad_sc_fit, ad_sp_fit, genes=list(common))
    mapping = tg.map_cells_to_space(
        adata_sc=ad_sc_fit,
        adata_sp=ad_sp_fit,
        device=args.device,
        mode="cells",
        num_epochs=args.epochs,
        random_state=args.seed,
    )

    weights = dense_map_x(mapping).astype(np.float32)
    spatial_coords = np.asarray(ad_sp_fit.obsm["spatial"], dtype=np.float32)
    if weights.shape == (ad_sc.n_obs, ad_sp_fit.n_obs):
        cell_coords = weights @ spatial_coords
    elif weights.shape == (ad_sp_fit.n_obs, ad_sc.n_obs):
        cell_coords = weights.T @ spatial_coords
    else:
        raise ValueError(f"Unexpected Tangram map shape {weights.shape}; expected cells x spots or spots x cells")

    ad_sc.obs["x_coord"] = cell_coords[:, 0]
    ad_sc.obs["y_coord"] = cell_coords[:, 1]
    ad_sc.obsm["spatial"] = cell_coords
    ensure_spatial_format(ad_sc, label=args.out_h5ad)
    ad_sc.uns["tangram_spatial_reference"] = str(Path(args.spatial_h5ad).resolve())
    ad_sc.uns["tangram_epochs"] = args.epochs
    ad_sc.uns["tangram_n_common_genes"] = int(len(common))
    ad_sc.write_h5ad(out, compression="gzip")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
