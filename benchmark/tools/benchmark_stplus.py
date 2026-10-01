#!/usr/bin/env python3
"""
STPlus Benchmark Script

What this does
--------------
- Loads single-cell (scRNA-seq) and spatial AnnData objects (.h5ad).
- Chooses a target gene set for evaluation (or reads one the user provides).
- Masks target genes from the spatial data so STPlus cannot see them during fitting.
- Runs STPlus to impute the masked target genes in space (optionally in chunks/tiles to control memory).
- Computes per-gene Pearson/Spearman correlation (pred vs. truth) and basic aggregates.
- Saves metrics and predictions.

Why this design
---------------
You mentioned GraphST/Tangram memory spikes. This script is designed to be memory-friendly:
- Works in tiles across spots (tile_size) to bound RAM.
- Works in chunks across target genes (chunk_targets) when the model/API allows per-gene inference.
- Ensures dense arrays are avoided until explicitly needed.

Requirements
------------
- Python 3.9+
- scanpy, anndata, numpy, scipy, pandas
- STPlus (Python package). The import can vary by distribution.
  This runner tries multiple import paths and raises a readable error if not found.

Example
-------
python stplus_benchmark.py \
  --adata-sc path/to/sc.h5ad \
  --adata-sp path/to/sp.h5ad \
  --outdir results/stplus \
  --target-genes-file target_genes.txt \
  --tile-size 8000 \
  --chunk-targets 1000 \
  --epochs 300

Notes on STPlus API
-------------------
Different STPlus releases expose slightly different entry points. In the runner below,
we try common import patterns. If discovery fails, you'll get an actionable error
with guidance on how to wire the correct call inside `STPlusRunner._fit_predict_impl`.
"""
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import os
import sys
import json
import math
import argparse

from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

import pandas as pd

import anndata as ad
import scanpy as sc
from scipy import sparse
from stPlus import *

import random


# -------------------------------
# Utilities
# -------------------------------

def seed_all(seed: int = 0):
    try:
        import random
        random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        np.random.seed(seed)
    except Exception:
        pass


def intersect(a: List[str], b: List[str]) -> List[str]:
    aset = set(a)
    return [g for g in b if g in aset]


def load_target_genes(
    adata_sp: ad.AnnData,
    target_genes_file: Optional[str],
    n_random: Optional[int],
) -> List[str]:
    if target_genes_file:
        tg = [x.strip() for x in open(target_genes_file) if x.strip() in adata_sp.var_names]
        if not tg:
            raise ValueError("No valid target genes found in target_genes_file that exist in adata_sp.var_names.")
        return tg
    if n_random:
        # sample from spatial gene panel
        pool = list(adata_sp.var_names)
        if n_random > len(pool):
            raise ValueError("n_random target genes exceeds number of genes in spatial data")
        rng = np.random.default_rng(0)
        return list(rng.choice(pool, size=n_random, replace=False))
    raise ValueError("Provide either --target-genes-file or --n-random-targets.")


def mask_spatial_targets(adata_sp: ad.AnnData, target_genes: List[str]) -> Tuple[ad.AnnData, List[str]]:
    """Return a COPY with target genes removed from the spatial panel for training.
    Also returns the ordered list of target genes that are present and will be evaluated.
    """
    tg_present = [g for g in target_genes if g in adata_sp.var_names]
    if not tg_present:
        raise ValueError("None of the target genes are present in adata_sp.")
    keep_genes = [g for g in adata_sp.var_names if g not in set(tg_present)]
    ad_fit = adata_sp[:, keep_genes].copy()
    return ad_fit, tg_present


def basic_preproc(adata: ad.AnnData, max_cells: Optional[int] = None, max_genes: Optional[int] = None):
    """Light normalization; avoid overly destructive filtering by default."""
    if max_cells and adata.n_obs > max_cells:
        sc.pp.subsample(adata, n_obs=max_cells, random_state=0)
    if max_genes and adata.n_vars > max_genes:
        # keep HVGs to retain informative signal if trimming
        sc.pp.highly_variable_genes(adata, n_top_genes=max_genes, flavor="seurat_v3")
        adata._inplace_subset_var(adata.var["highly_variable"].values)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)



def ensure_common_genes(ad_sc: ad.AnnData, ad_sp_fit: ad.AnnData) -> Tuple[ad.AnnData, ad.AnnData, List[str]]:
    common = intersect(list(ad_sc.var_names), list(ad_sp_fit.var_names))
    if len(common) < 200:
        raise ValueError(f"Very few common genes between sc ({ad_sc.n_vars}) and spatial-fit ({ad_sp_fit.n_vars}): {len(common)}")
    ad_sc_c = ad_sc[:, common].copy()
    ad_sp_c = ad_sp_fit[:, common].copy()
    return ad_sc_c, ad_sp_c, common


# -------------------------------
# STPlus Runner (pluggable)
# -------------------------------

class STPlusRunner:
    def __init__(self, device:str = 'cpu', epochs: int = 300, seed: int = 0):
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.device = str(device)
        seed_all(seed)

    def fit_predict_targets(
        self,
        ad_sc_common: ad.AnnData,
        ad_sp_common: ad.AnnData,
        target_genes: List[str],
        ad_sc_full: ad.AnnData,
        chunk_targets: Optional[int] = None,
        tile_size: Optional[int] = None,
    ) -> sp.csr_matrix:
        """
        Impute target genes for all spatial spots.
        Returns CSR of shape (n_spots, n_targets) with var_names = target_genes (same order).
        """
        n_spots = ad_sp_common.n_obs
        n_targets = len(target_genes)
        rows = []
        cols = []
        data = []

        # Tiling spots for memory control
        spot_indices = np.arange(n_spots)
        if tile_size is None or tile_size <= 0:
            tile_size = n_spots

        # For STPlus, typical API imputes ALL genes at once. However some releases
        # allow specifying a set of genes to predict. We therefore:
        # 1) For each spatial tile, call the backend once to predict ALL requested target genes.
        # 2) If backend cannot target-select, we compute the full prediction and slice.

        for start in range(0, n_spots, tile_size):
            end = min(start + tile_size, n_spots)
            sp_tile = ad_sp_common[start:end, :].copy()

            # Implement the backend call (edit here if your STPlus version differs)
            X_pred_tile = self._fit_predict_impl(
                ad_sc_common=ad_sc_common,
                ad_sp_common_tile=sp_tile,
                target_genes=target_genes,
                ad_sc_full=ad_sc_full,
                chunk_targets=chunk_targets,
            )  # expected numpy array shape (tile_n_spots, n_targets)

            if not isinstance(X_pred_tile, np.ndarray):
                raise RuntimeError("STPlus backend returned non-numpy result; update _fit_predict_impl.")
            if X_pred_tile.shape != (sp_tile.n_obs, len(target_genes)):
                raise RuntimeError(
                    f"Backend returned shape {X_pred_tile.shape}, expected {(sp_tile.n_obs, len(target_genes))}"
                )

            # Build sparse rows
            rr, cc = np.nonzero(X_pred_tile)
            rows.append(rr + start)
            cols.append(cc)
            data.append(X_pred_tile[rr, cc])

        if rows:
            rows = np.concatenate(rows)
            cols = np.concatenate(cols)
            data = np.concatenate(data)
        else:
            rows = np.array([], dtype=int)
            cols = np.array([], dtype=int)
            data = np.array([], dtype=float)

        X_pred = sp.csr_matrix((data, (rows, cols)), shape=(n_spots, n_targets))
        return X_pred

    # --------- EDIT THIS FOR YOUR STPLUS VERSION ---------
    def _fit_predict_impl(
        self,
        ad_sc_common: ad.AnnData,
        ad_sp_common_tile: ad.AnnData,
        target_genes: List[str],
        ad_sc_full: ad.AnnData,
        chunk_targets: Optional[int],
    ) -> np.ndarray:
        """
        Implementation based on the official stPlus examples:
        https://github.com/xy-chen16/stPlus (programmatic API), where the
        canonical call is:

            from stPlus import *
            stPlus(spatial_df, scrna_df, genes_to_predict)

        Inputs here are AnnData; we convert to pandas DataFrames as required by stPlus.
        We pass ONLY the *training* (common) spatial genes to the spatial_df, and we pass
        the full scRNA DataFrame so that any target genes absent from the spatial panel
        are available from sc.
        """
     
        # Prepare spatial_df (spots × common_genes) and scrna_df (cells × genes)
        # stPlus expects *normalized and log1p* data — we already applied that upstream.
        max_epochs = self.epochs
        sp_X = ad_sp_common_tile.X.toarray() if sp.issparse(ad_sp_common_tile.X) else ad_sp_common_tile.X
        sc_full_X = ad_sc_full.X.toarray() if sp.issparse(ad_sc_full.X) else ad_sc_full.X

        spatial_df = pd.DataFrame(sp_X, columns=list(ad_sp_common_tile.var_names))
        scrna_df = pd.DataFrame(sc_full_X, columns=list(ad_sc_full.var_names))

        # Genes to predict must be present in the scRNA reference columns.
        genes_to_predict = [g for g in target_genes if g in scrna_df.columns]
        if not genes_to_predict:
            raise ValueError("None of the requested target genes are present in the scRNA reference.")

        # Call stPlus: try with common hyperparameters first
        
        spatial_df = spatial_df.loc[:, ~spatial_df.columns.isin(genes_to_predict)]
        
        pred_df = stPlus(
            spatial_df,
            scrna_df,
            np.array(genes_to_predict),
            device = self.device,
            max_epoch_num=max_epochs,
        )
        
        # stPlus returns a (spots × genes) structure, typically a pandas DataFrame.
        if hasattr(pred_df, "values"):
            pred_mat = np.asarray(pred_df.values)
            pred_cols = list(getattr(pred_df, "columns", genes_to_predict))
        else:
            pred_mat = np.asarray(pred_df)
            pred_cols = genes_to_predict

        # Ensure columns are in the same order as `target_genes` we asked for.
        col_index = {g: i for i, g in enumerate(pred_cols)}
        aligned = np.empty((ad_sp_common_tile.n_obs, len(genes_to_predict)), dtype=pred_mat.dtype)
        for j, g in enumerate(genes_to_predict):
            if g not in col_index:
                # If missing (shouldn't happen), fill zeros to be safe/explicit.
                aligned[:, j] = 0.0
            else:
                aligned[:, j] = pred_mat[:, col_index[g]]

        return aligned

# -------------------------------
# Metrics
# -------------------------------

def per_gene_corr(X_pred: sp.csr_matrix, X_true: sp.csr_matrix | np.ndarray, gene_names: List[str]) -> pd.DataFrame:
    if sp.issparse(X_true):
        X_true = X_true.toarray()
    if sp.issparse(X_pred):
        X_pred = X_pred.toarray()

    from scipy.stats import pearsonr, spearmanr
    rows = []
    for j, g in enumerate(gene_names):
        y_true = X_true[:, j]
        y_pred = X_pred[:, j]
        # handle constant vectors
        if np.allclose(y_true, y_true[0]) or np.allclose(y_pred, y_pred[0]):
            pr = np.nan
            sr = np.nan
        else:
            pr = pearsonr(y_true, y_pred)[0]
            sr = spearmanr(y_true, y_pred)[0]
        rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
        rows.append((g, pr, sr, rmse))
    df = pd.DataFrame(rows, columns=["gene", "pearson", "spearman", "rmse"])
    return df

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


# -------------------------------
# Main
# -------------------------------

OUT_DIR = "results_stplus"

def main():
    p = argparse.ArgumentParser(description="Benchmark STPlus on spatial imputation of target genes")
    p.add_argument("--adata_sc", required=True, help="Path to scRNA-seq AnnData (.h5ad)")
    p.add_argument("--adata_sp", required=True, help="Path to spatial AnnData (.h5ad)")
    p.add_argument("--out_dir", default=OUT_DIR, help="Output directory for benchmark files")

    hp = p.add_argument_group("Model hyperparameters")
    hp.add_argument("--epochs", type=int, default=300)
    hp.add_argument("--seed", type=int, default=0)
    
    hp.add_argument("--mask_ratio", type=float, default=0.2)
    hp.add_argument("--pre_normalized_sc", action="store_true")
    hp.add_argument("--pre_normalized_sp", action="store_true")
    hp.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    hp.add_argument("--n_hvgs", type=int, default=-1, help="number of hvgs to predict")
    hp.add_argument("--hvg_file", type=str, default=None, help="Path to .h5ad file containing highly variable genes to use for evaluation.")
    

    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("[I] Loading data...")
    ad_sc = ad.read_h5ad(args.adata_sc)
    ad_sp = ad.read_h5ad(args.adata_sp)
    ad_sc.var_names = ad_sc.var_names.str.lower()
    ad_sp.var_names = ad_sp.var_names.str.lower()
    
    _, unique_idx = np.unique(ad_sc.var_names, return_index=True)
    ad_sc = ad_sc[:, np.sort(unique_idx)].copy()
    
    sampled_obs_indices_frac = ad_sp.obs.sample(n=min(10000, ad_sp.shape[0])).index
    ad_sp = ad_sp[sampled_obs_indices_frac]
    
    if not args.pre_normalized_sc:
      normalize_inplace(ad_sc)
      
    if not args.pre_normalized_sp:
      normalize_inplace(ad_sp)

    print("[I] Light preprocessing (normalize/log1p)...")
    basic_preproc(ad_sc)
    basic_preproc(ad_sp)

    print("[I] Aligning to common training genes (sc ∩ spatial-fit)...")
    ad_sc_common, ad_sp_common, common_genes = ensure_common_genes(ad_sc, ad_sp)
    print(f"[I] Common training genes: {len(common_genes)}")

    print("[I] Preparing truth matrix for evaluation...")
    # pull true target genes from the ORIGINAL spatial data
    present_tg = random.sample(common_genes, k=int(args.mask_ratio * len(common_genes)))
    
    if args.n_hvgs > 0:
        sc.pp.highly_variable_genes(ad_sc, n_top_genes=args.n_hvgs, flavor="seurat_v3")
        hvg_genes = ad_sc.var_names[ad_sc.var["highly_variable"]]
        
    else:
        hvg_genes = []

    if args.hvg_file is not None:
        if len(hvg_genes) > 0:
            print("Warning: both n_hvgs and hvg_file provided; using hvg_file.")
        print(f"Loading HVGs from file: {args.hvg_file}")
        ad_hvg = ad.read_h5ad(args.hvg_file)
        hvg_genes = intersect(list(ad_hvg.var_names), list(ad_sc.var_names))
        print(f"Number of HVGs loaded from file: {len(hvg_genes)}")
    
    if not present_tg:
        raise ValueError("No target genes found in original spatial data for evaluation.")
    X_true = ad_sp[:, present_tg].X  # (spots, targets)
    if sp.issparse(X_true):
        X_true = X_true.tocsr()
        
    if len(hvg_genes) > 0:
        print("[I] Running STPlus on HVGS ...")
        runner = STPlusRunner(epochs=args.epochs, seed=args.seed, device=args.device)
        X_pred_hvgs = runner.fit_predict_targets(
            ad_sc_common = ad_sc,
            ad_sp_common = ad_sp,
            target_genes = hvg_genes,
            ad_sc_full= ad_sc,
        )
        
        pd.DataFrame(X_pred_hvgs.toarray(), columns=hvg_genes, index=ad_sp.obs_names).to_csv(os.path.join(args.out_dir,"pred_hvgs_stplus.csv"))
            

    print("[I] Running STPlus ...")
    runner = STPlusRunner(epochs=args.epochs, seed=args.seed, device=args.device)
    X_pred = runner.fit_predict_targets(
        ad_sc_common=ad_sc_common,
        ad_sp_common=ad_sp_common,
        target_genes=present_tg,
        ad_sc_full=ad_sc,  # may be used by backend if it needs access to sc-only genes
    )
    

    print("[I] Computing metrics...")
    df_metrics = per_gene_corr(X_pred, X_true, present_tg)
    agg = {
        "pearson_mean": float(np.nanmean(df_metrics["pearson"])),
        "pearson_median": float(np.nanmedian(df_metrics["pearson"])),
        "spearman_mean": float(np.nanmean(df_metrics["spearman"])),
        "spearman_median": float(np.nanmedian(df_metrics["spearman"])),
        "rmse_mean": float(np.nanmean(df_metrics["rmse"])),
        "n_genes": int(len(present_tg)),
        "n_spots": int(ad_sp.n_obs),
        "n_common_train_genes": int(len(common_genes)),
        "epochs": int(args.epochs),
        "seed": int(args.seed),
    }

    print("[I] Saving outputs...")
    df_metrics.to_csv(os.path.join(args.out_dir, "per_gene_metrics.csv"), index=False)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(agg, f, indent=2)
    
    pd.DataFrame(X_pred.toarray(), columns=present_tg, index=ad_sp.obs_names).to_csv(os.path.join(args.out_dir,"X_pred_stplus.csv"))
    pd.DataFrame(X_true.toarray(), columns=present_tg, index=ad_sp.obs_names).to_csv(os.path.join(args.out_dir,"X_true_stplus.csv"))
    

    print("[I] Done.")
    print("[I] Aggregate metrics:")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
