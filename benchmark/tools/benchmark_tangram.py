#!/usr/bin/env python3
"""
benchmark_tangram.py  (v0.2)

- Limits cells to max 3,000 (default) from BOTH Xenium and scRNA.
- LSGO mode unchanged (mask among shared), but runs on the 3k subsamples.

Install:
  pip install tangram-sc torch anndata scanpy scikit-learn scipy numpy matplotlib
"""

import os
import math
import json
import argparse
import numpy as np
import pandas as pd
from typing import List, Dict

import anndata as ad
import scanpy as sc
import tangram as tg
from scipy import sparse
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from scipy import sparse
import gc


def ensure_csr_float32(adata):
    if sparse.issparse(adata.X):
        adata.X = adata.X.tocsr().astype(np.float32)
    else:
        # convert dense to sparse if it’s big
        adata.X = sparse.csr_matrix(adata.X.astype(np.float32))


# ------------------------
# Helpers
# ------------------------


def toarray(x) -> np.ndarray:
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)


def intersect_genes(genes_a: List[str], genes_b: List[str]):
    set_b = {g: i for i, g in enumerate(genes_b)}
    idx_a, idx_b, shared = [], [], []
    for i, g in enumerate(genes_a):
        if g in set_b:
            idx_a.append(i)
            idx_b.append(set_b[g])
            shared.append(g)
    return np.array(idx_a, int), np.array(idx_b, int), shared


def stratified_mask_genes_by_mean(
    X: np.ndarray, mask_frac: float, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_genes = X.shape[1]
    means = X.mean(axis=0)
    bins = np.quantile(means, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    mask = np.zeros(n_genes, dtype=bool)
    for b in range(5):
        lo, hi = bins[b], bins[b + 1]
        idx = np.where((means >= lo) & (means <= hi))[0]
        if idx.size == 0:
            continue
        k = max(1, int(round(mask_frac * idx.size)))
        chosen = rng.choice(idx, size=k, replace=False)
        mask[chosen] = True
    return mask

def _safe_center_norm(X, eps=1e-12):
    """
    Center each row, return (centered, row_norms_as_colvec).
    """
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(axis=1, keepdims=True)
    n = np.linalg.norm(Xc, axis=1, keepdims=True)  # (n_rows, 1)
    n[n < eps] = np.inf  # constant rows -> undefined corr; will yield 0 after division
    return Xc, n

def compute_pearson_column_similarity(true_expr, pred_expr):
    """
    Pearson corr between columns (genes) of true_expr and pred_expr.
    Returns (n_genes, n_genes): rows = pred genes, cols = true genes.
    """
    true_expr_T = np.asarray(true_expr, dtype=np.float64).T  # (n_genes, n_samples)
    pred_expr_T = np.asarray(pred_expr, dtype=np.float64).T

    if true_expr_T.shape[1] != pred_expr_T.shape[1]:
        raise ValueError("true_expr and pred_expr must have the same number of rows/samples.")

    T_c, T_n = _safe_center_norm(true_expr_T)
    P_c, P_n = _safe_center_norm(pred_expr_T)

    sim = (P_c @ T_c.T) / (P_n @ T_n.T)      # cosine on centered rows
    np.clip(sim, -1.0, 1.0, out=sim)         # numeric safety
    return sim

def per_gene_correlations(true_expr, pred_expr):
    """
    Returns:
      corr_per_gene: vector of length n_genes with Pearson corr for each matched gene (column i vs column i)
      mean_corr: average (nan-safe) of corr_per_gene
    """
    S = compute_pearson_column_similarity(true_expr, pred_expr)  # (n_genes, n_genes)
    corr_per_gene = np.diag(S).astype(float)
    mean_corr = np.nanmean(corr_per_gene)
    return corr_per_gene, float(mean_corr)

def per_gene_corr(X_true: np.ndarray, X_pred: np.ndarray) -> np.ndarray:
    out = np.zeros(X_true.shape[1], dtype=float)
    for j in range(X_true.shape[1]):
        x = X_true[:, j]
        y = X_pred[:, j]
        if np.allclose(x.std(), 0) or np.allclose(y.std(), 0):
            out[j] = 0.0
        else:
            out[j] = float(np.corrcoef(x, y)[0, 1])
    return out


def per_cell_corr(X_true: np.ndarray, X_pred: np.ndarray) -> np.ndarray:
    out = np.zeros(X_true.shape[0], dtype=float)
    for i in range(X_true.shape[0]):
        x = X_true[i, :]
        y = X_pred[i, :]
        if np.allclose(x.std(), 0) or np.allclose(y.std(), 0):
            out[i] = 0.0
        else:
            out[i] = float(np.corrcoef(x, y)[0, 1])
    return out


def fraction_above_threshold(
    corrs: np.ndarray, thresholds=(0.3, 0.5, 0.95)
) -> Dict[str, float]:
    return {f"frac_r>{t}": float(np.mean(corrs > t)) for t in thresholds}


def plot_recall_density(
    recalls, threshold=0.95, title="Recall Density (Genes)", save_path=None
):
    recalls = np.asarray(recalls, dtype=np.float64)
    pct_pass = np.mean(recalls >= threshold) * 100
    n_pass = np.sum(recalls >= threshold)
    n_total = len(recalls)

    kde = gaussian_kde(recalls)
    xs = np.linspace(0, 1, 200)
    ys = kde(xs)

    plt.figure(figsize=(6, 4))
    plt.plot(xs, ys, lw=2)
    plt.fill_between(xs, ys, alpha=0.2)
    plt.axvline(threshold, linestyle="--", linewidth=2)
    plt.text(
        threshold + 0.01,
        max(ys) * 0.8,
        f">{threshold:.2f}: {n_pass}/{n_total} ({pct_pass:.1f}%)",
        fontsize=10,
        va="center",
    )
    plt.title(title)
    plt.xlabel("Recall")
    plt.ylabel("Density")
    plt.xlim(0, 1)
    plt.tight_layout()
    if save_path is None:
        plt.show()
    else:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()


def normalize_inplace(adata):
    import scanpy as sc

    sc.pp.normalize_total(adata, target_sum=1e4, inplace=True)
    sc.pp.log1p(adata)  # preserves sparsity
    ensure_csr_float32(adata)


def subsample_adata(adata: ad.AnnData, max_cells: int, seed: int) -> ad.AnnData:
    """Randomly subsample rows to at most max_cells."""
    if adata.n_obs <= max_cells:
        return adata
    rng = np.random.default_rng(seed)
    idx = rng.choice(adata.n_obs, size=max_cells, replace=False)
    return adata[idx, :].copy()


# ------------------------
# Tangram core
# ------------------------

def align_adata(adata1, adata2):
    """Align adata2 to adata1 by genes in adata1, fill missing with zeros."""
    genes1 = list(adata1.var_names)
    genes2 = list(adata2.var_names)
    _, idx2, shared = intersect_genes(genes1, genes2)

    data2_aligned = np.zeros((adata2.n_obs, len(genes1)), dtype=np.float32)
    data2_aligned[:, [genes1.index(g) for g in shared]] = toarray(
        adata2.X[:, idx2]
    ).astype(np.float32)

    adata2_aligned = ad.AnnData(
        X=data2_aligned,
        obs=adata2.obs.copy(),
        var=adata1.var.copy(),
    )
    return adata2_aligned

def map_and_project_by_spatial_tiles(
    ad_sc_fit,
    ad_sp_fit,
    target_genes,
    tile_size=10000,
    mode="cells",
    cluster_label=None,
    device="cpu",
    epochs=500,
    seed=0,

):
    
    current_directory = os.getcwd()
    # 1) (Optional) cluster mode
    if mode == "clusters" and (
        cluster_label is None or cluster_label not in ad_sc_fit.obs
    ):
        sc.pp.pca(ad_sc_fit, n_comps=30, svd_solver="arpack")
        sc.pp.neighbors(ad_sc_fit, n_neighbors=15)
        sc.tl.leiden(ad_sc_fit, resolution=0.6)
        ad_sc_fit.obs["cluster"] = ad_sc_fit.obs["leiden"]
        cluster_label = "cluster"

    # 2) Filter target genes to those actually available after pp_adatas
    target_genes = [g for g in target_genes if g in ad_sc_fit.var_names]

    if len(target_genes) == 0:
        raise ValueError(
            "No target genes remain after preprocessing; check naming/layers/zeros."
        )
    
    n_spots = ad_sp_fit.n_obs
    tiles = math.ceil(n_spots / tile_size)

    X_blocks = []
    spot_blocks = []
    

    # Keep a frozen sc object for mapping & projection (no pp_adatas inside the loop!)
    ad_sc_frozen = ad_sc_fit.copy()  # already preprocessed

    for t in range(tiles):
        print(
            f"Current Working Directory: {current_directory} Processing tile %d / %d ..."
            % (t + 1, tiles)
        )
        lo = t * tile_size
        hi = min(n_spots, (t + 1) * tile_size)
        # Slice spatial tile ONLY by rows; columns are already aligned to genes_used
        sp_tile = ad_sp_fit[lo:hi, :].copy()

        # === NO tg.pp_adatas(ad_sc_frozen, sp_tile) here ===
        # The model was defined on genes_used; keep it fixed.

        train_genes = [g for g in ad_sc_frozen.var_names if not g in target_genes]
        ad_sc_train = ad_sc_frozen[:, train_genes].copy()
        ad_sp_train = sp_tile[:, train_genes].copy()
        ad_sc_test = ad_sc_frozen[:, target_genes].copy()
        #ad_sp_test = sp_tile[:, target_genes].copy()
        

        tg.pp_adatas(ad_sc_train, ad_sp_train)  # no change

        # 3) Map
        
        # exclude target genes from fitting
        ad_sp_train = ad_sp_train[:, [g for g in ad_sp_train.var_names if g not in target_genes]].copy()
        
        ad_map = tg.map_cells_to_space(
            adata_sc=ad_sc_train,
            adata_sp=ad_sp_train,
            device=device,
            mode=mode,
            cluster_label=cluster_label,
            num_epochs=epochs,
            random_state=seed,
        )

        # Keep SC order Tangram used (needed by project_genes)
        ad_map.uns["tangram_sc_order"] = list(ad_sc_frozen.obs_names)
        # 4) Project the desired target genes (subset sc to those targets)
        #tg.pp_adatas(ad_sc_test, ad_sp_test)  # no change
        
        ad_sc_test_copy = ad_sc_test.copy()
        ad_genes = tg.project_genes(ad_map, ad_sc_test, cluster_label=cluster_label if mode == "clusters" else None, scale=True)
        # Safety guard: ensure we actually have columns
        ad_genes = align_adata(ad_sc_test_copy, ad_genes)
                
        if ad_genes.n_vars == 0:
            raise RuntimeError(
                f"Tile {t}: project_genes produced 0 genes. "
                "Likely your target_genes are not in the training set or got dropped earlier."
            )

        X_tile = ad_genes.X.astype(np.float32, copy=False)
        X_blocks.append(X_tile)
        spot_blocks.append(sp_tile.obs_names.to_numpy())

        gc.collect()
    # Stitch
    X_all = np.vstack(X_blocks)
    spots_all = np.concatenate(spot_blocks)
    return X_all, spots_all


def tangram_fit_and_project(
    adata_sc_fit,  # scRNA subset with FIT genes (shared/unmasked)
    adata_sp_fit,  # spatial subset with FIT genes
    target_genes,  # list[str] genes to project (may NOT be in spatial)
    adata_sc_full,  # FULL scRNA (to slice target genes)
    device="cpu",
    epochs=500,
    random_state=0,
):
    # exclue target genes from fitting
    
    sp_fit = adata_sp_fit.copy()
    sp_fit = sp_fit[:, [g for g in sp_fit.var_names if g not in target_genes]].copy()
    
    # 1) Train mapping on FIT genes
    sc_fit = adata_sc_fit.copy()
    fit_genes = list(sp_fit.var_names)  # ensure identical gene order
    sc_fit = sc_fit[:, fit_genes].copy()
    tg.pp_adatas(sc_fit, sp_fit, genes=fit_genes)

    ad_map = tg.map_cells_to_space(
        adata_sc=sc_fit,
        adata_sp=sp_fit,
        device=device,
        mode="cells",
        num_epochs=epochs,
        random_state=random_state,
    )

    # 2) Targets from FULL scRNA (drop missing)
    target_genes = [g for g in target_genes if g in adata_sc_full.var_names]
    if not target_genes:
        raise SystemExit("[ERROR] No target genes present in scRNA after filtering.")
    sc_targets = adata_sc_full[:, target_genes].copy()

    # IMPORTANT: row order must match sc_fit used in mapping
    sc_targets = sc_targets[sc_fit.obs_names, :].copy()

    # 3) Project — ONLY TWO POSITIONAL ARGS, rest as keywords
    ad_genes = tg.project_genes(
        ad_map,
        sc_targets,
        cluster_label=None,  # cell-level projection (no clusters)
        scale=True,
    )

    # ad_genes: (spatial cells × target_genes)
    return toarray(ad_genes.X), sc_targets.var_names


# ------------------------
# Main
# ------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Tangram benchmark for Xenium gene imputation."
    )
    parser.add_argument("--xenium_h5ad", type=str, required=True)
    parser.add_argument("--scrna_h5ad", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["LSGO"], default="LSGO")
    parser.add_argument("--mask_frac", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--save_imputed", action="store_true")
    parser.add_argument("--hvg_file", type=str, default=None,
                        help="Path to .h5ad file containing highly variable genes to predict.")
    # New controls:
    parser.add_argument(
        "--max_cells",
        type=int,
        default=10000,
        help="Subsample each dataset to at most this many cells (rows).",
    )

    parser.add_argument(
        "--pre_normalized_sc",
        action="store_true",
        help="scRNA is already normalize_total+log1p; skip re-normalization.",
    )

    parser.add_argument(
        "--pre_normalized_sp",
        action="store_true",
        help="Spatial is already normalize_total(1e4)+log1p; skip script normalization.",
    )
    
    parser.add_argument(
        "--n_hvgs",
        default=-1, type=int, help="Number of HVGs to predict."
    )
    
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Load + normalize
    ad_sp = ad.read_h5ad(args.xenium_h5ad)
    ad_sc = ad.read_h5ad(args.scrna_h5ad)

    ad_sp.var_names = ad_sp.var_names.astype(str).str.lower()
    ad_sc.var_names = ad_sc.var_names.astype(str).str.lower()
    ad_sp.var_names_make_unique()
    ad_sc.var_names_make_unique()

    # Subsample to max_cells BEFORE normalization (either order is fine; keeping total-count normalize afterward)
    if args.max_cells > 0:
        ad_sp = subsample_adata(ad_sp, args.max_cells, args.seed)
        ad_sc = subsample_adata(ad_sc, args.max_cells, args.seed)

    if not args.pre_normalized_sp:
        normalize_inplace(ad_sp)  # usually spatial needs it
    if not args.pre_normalized_sc:
        normalize_inplace(ad_sc)

    # Shared genes for alignment/LSGO masking
    _, _, shared = intersect_genes(list(ad_sp.var_names), list(ad_sc.var_names))

    cells_sp = list(ad_sp.obs_names)
    hvg_genes = []
    if args.n_hvgs > 0:
        sc.pp.highly_variable_genes(ad_sc, n_top_genes=args.n_hvgs, flavor="seurat_v3")
        hvg_genes = list(ad_sc.var_names[ad_sc.var["highly_variable"]])
        
    if args.hvg_file is not None:
        if args.n_hvgs > 0:
            print("Warning: both n_hvgs and hvg_file provided; using hvg_file.")
        print(f"Loading HVGs from file: {args.hvg_file}")
        ad_hvg = ad.read_h5ad(args.hvg_file)
        _, _, hvg_genes = intersect_genes(list(ad_hvg.var_names), list(ad_sc.var_names))
        
        print(f"Number of HVGs loaded from file: {len(hvg_genes)}")
    
    if len(hvg_genes) > 0:
        ad_sp_fit = ad_sp[:, shared].copy()
        ad_sc_fit = ad_sc[:, list(set(shared + hvg_genes))].copy()
        
        X_pred_hvgs, spots_order = map_and_project_by_spatial_tiles(
            ad_sc_fit=ad_sc_fit,
            ad_sp_fit=ad_sp_fit,
            target_genes=hvg_genes,  # predict the masked ones
            tile_size=5000,  # tune: 5k–15k usually safe
            mode="cells",  # or "clusters" if still too big
            cluster_label=None,  # set automatically in clusters mode if needed
            device=args.device,
            epochs=args.epochs,
            seed=args.seed
        )
        
        pd.DataFrame(X_pred_hvgs, index=cells_sp, columns=hvg_genes).to_csv(
            os.path.join(args.out_dir, "pred_hvgs_tangram.csv")
        )

    if args.mode == "LSGO":
        # Work on shared genes only (as masking domain)
        ad_sp_shared = ad_sp[:, shared].copy()
        ad_sc_shared = ad_sc[:, shared].copy()

        X_sp_shared = toarray(ad_sp_shared.X)
        mask = stratified_mask_genes_by_mean(X_sp_shared, args.mask_frac, args.seed)
        fit_genes = [g for g, keep in zip(shared, ~mask) if keep]
        eval_genes = [g for g, m in zip(shared, mask) if m]

        fit_genes_mapped = [g for g in fit_genes if g in ad_sp.var_names]
        eval_genes_mapped = [g for g in eval_genes if g in ad_sp.var_names]

        if len(eval_genes_mapped) == 0:
            raise SystemExit(
                "[ERROR] No masked eval genes found in spatial var_names after mapping."
            )

        ad_sp_fit = ad_sp[:, fit_genes_mapped + eval_genes_mapped].copy()
        ad_sc_fit = ad_sc[:, fit_genes_mapped + eval_genes_mapped].copy()

        X_pred, spots_order = map_and_project_by_spatial_tiles(
            ad_sc_fit=ad_sc_fit,
            ad_sp_fit=ad_sp_fit,
            target_genes=eval_genes_mapped,  # predict the masked ones
            tile_size=5000,  # tune: 5k–15k usually safe
            mode="cells",  # or "clusters" if still too big
            cluster_label=None,  # set automatically in clusters mode if needed
            device=args.device,
            epochs=args.epochs,
            seed=args.seed,
        )

        X_true = toarray(ad_sp[:, eval_genes_mapped].X)
        # Save matrices
        pd.DataFrame(X_true, index=cells_sp, columns=eval_genes_mapped).to_csv(
            os.path.join(args.out_dir, "X_true_masked_tangram.csv")
        )
        pd.DataFrame(X_pred, index=cells_sp, columns=eval_genes_mapped).to_csv(
            os.path.join(args.out_dir, "X_pred_masked_tangram.csv")
        )
        

        gene_corr = per_gene_corr(X_true, X_pred)
        cell_corr = per_cell_corr(X_true, X_pred)
        frac = fraction_above_threshold(gene_corr)

        summary = {
            "mode": "LSGO",
            "n_cells": int(X_true.shape[0]),
            "n_genes_masked_eval": int(X_true.shape[1]),
            "gene_corr_mean": float(gene_corr.mean() if gene_corr.size else 0.0),
            "gene_corr_median": float(np.median(gene_corr) if gene_corr.size else 0.0),
            "cell_corr_mean": float(cell_corr.mean() if cell_corr.size else 0.0),
            **frac,
        }
        with open(
            os.path.join(args.out_dir, "summary_LSGO_tangram.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(summary, f, indent=2)

        plot_recall_density(
            gene_corr,
            threshold=0.95,
            title="Recall Density (Genes) — Tangram LSGO",
            save_path=os.path.join(args.out_dir, "corr_density_tangram.png"),
        )

        print("=== LSGO (Tangram) Summary ===")
        for k, v in summary.items():
            print(f"{k}: {v}")

    else:
        print("unknown mode:", args.mode)


if __name__ == "__main__":
    main()
