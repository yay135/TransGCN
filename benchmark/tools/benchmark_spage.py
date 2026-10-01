#!/usr/bin/env python3
"""
benchmark_spage.py  (v0.3, CORAL + MNN + CCA)

A reproducible SpaGE-style baseline for imputing genes into Xenium (or other
single-cell-resolution spatial) datasets from a paired scRNA-seq reference.

Alignment options (unpaired-friendly):
  - coral  : CORAL covariance alignment (unpaired OK)
  - mnn    : Mutual Nearest Neighbor anchor regression (unpaired OK)
  - cca    : Canonical Correlation Analysis (requires paired rows; same n_obs)

Two modes:
  1) LSGO  (Leave-Some-Genes-Out on Xenium): hide a fraction of genes and impute them.
  2) X2X   (Cross-modality scRNA -> Xenium): learn mapping on shared genes; impute all others.

Inputs:
  - Xenium and scRNA .h5ad files (AnnData) with var_names as gene symbols.
  - Rows = cells/spots, Columns = genes.
  - Requires: numpy, scipy, scikit-learn, anndata (scanpy optional).

Outputs:
  - Per-gene metrics CSV
  - Summary JSON with aggregate metrics
  - Optional imputed expression .npz (if --save_imputed)
"""

import os
import json
import argparse
import numpy as np
from numpy.typing import ArrayLike
from typing import Tuple, Dict, List
from dataclasses import dataclass
import pandas as pd
import scanpy as sc


# Minimal deps; ensure sklearn & anndata available
try:
    import anndata as ad
except Exception as e:
    raise SystemExit("This script requires 'anndata'. Install via: pip install anndata scanpy") from e

from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import CCA
from scipy import sparse


# ------------------------
# Utilities
# ------------------------

def set_seed(seed: int = 0):
    np.random.seed(seed)


def toarray(x) -> np.ndarray:
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)


def subsample_adata(adata: ad.AnnData, max_cells: int, seed: int) -> ad.AnnData:
    """Randomly subsample rows to at most max_cells."""
    if adata.n_obs <= max_cells:
        return adata
    rng = np.random.default_rng(seed)
    idx = rng.choice(adata.n_obs, size=max_cells, replace=False)
    return adata[idx, :].copy()

def log1p_cpm(X: np.ndarray, scale: float = 1e4) -> np.ndarray:
    """Counts-per-million (or per 'scale'), then log1p."""
    X = np.asarray(X, dtype=np.float64)
    lib = X.sum(axis=1, keepdims=True)
    lib[lib == 0] = 1.0
    X = X / lib * scale
    return np.log1p(X)


def zscore_genes(X: np.ndarray, axis: int = 0, eps: float = 1e-8) -> np.ndarray:
    """Z-score across cells (axis=0 => per gene)."""
    mu = X.mean(axis=0, keepdims=True) if axis == 0 else X.mean(axis=1, keepdims=True)
    sd = X.std(axis=0, keepdims=True) if axis == 0 else X.std(axis=1, keepdims=True)
    sd = np.maximum(sd, eps)
    return (X - mu) / sd


def intersect_genes(genes_a: List[str], genes_b: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    set_b = {g: i for i, g in enumerate(genes_b)}
    idx_a = []
    idx_b = []
    shared = []
    for i, g in enumerate(genes_a):
        if g in set_b:
            idx_a.append(i)
            idx_b.append(set_b[g])
            shared.append(g)
    return np.array(idx_a, dtype=int), np.array(idx_b, dtype=int), shared


def stratified_mask_genes_by_mean(X: np.ndarray, mask_frac: float, seed: int = 0) -> np.ndarray:
    """
    Create a boolean mask for genes to hide, stratified by mean expression across cells.
    Returns: mask array of shape (n_genes,), True => gene is MASKED (hidden).
    """
    set_seed(seed)
    n_genes = X.shape[1]
    means = X.mean(axis=0)
    # Stratify into 5 bins by mean
    bins = np.quantile(means, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    mask = np.zeros(n_genes, dtype=bool)
    for b in range(5):
        lo, hi = bins[b], bins[b+1]
        idx = np.where((means >= lo) & (means <= hi))[0]
        if idx.size == 0: 
            continue
        k = max(1, int(np.round(mask_frac * idx.size)))
        chosen = np.random.choice(idx, size=k, replace=False)
        mask[chosen] = True
    return mask


@dataclass
class SpaGEConfig:
    n_components_pca: int = 50     # initial PCA before alignment
    n_components: int = 30         # CCA components (used only if align=='cca')
    knn: int = 50
    temperature: float = 1.0       # softmax temperature for distance weighting
    standardize: bool = True       # z-score genes prior to PCA
    # MNN options
    mnn_k: int = 20
    mnn_max_pairs: int = 200000
    ridge: float = 1e-3            # L2 for MNN linear map


class SpaGEBaseline:
    """
    A pragmatic SpaGE-style baseline with multiple alignment options:
      - Preprocess both modalities similarly (log1p-CPM, optional zscore).
      - PCA in each domain (shared genes only).
      - Align latent spaces using:
         * CCA  (paired samples; same number & order),
         * CORAL (covariance alignment; unpaired OK),
         * MNN   (mutual nearest neighbors + ridge regression map; unpaired OK).
      - kNN regression from scRNA to spatial in the aligned space.
    """

    def __init__(self, cfg: SpaGEConfig, align: str = "coral"):
        self.cfg = cfg
        self.align = align.lower()
        assert self.align in {"cca", "coral", "mnn"}
        self.pca_scrna = PCA(n_components=cfg.n_components_pca, random_state=0)
        self.pca_sp = PCA(n_components=cfg.n_components_pca, random_state=0)
        self.cca = CCA(n_components=cfg.n_components, max_iter=500, scale=False)
        self.nn = None
        self.scrna_latent = None
        # CORAL params
        self._mean_sc = None
        self._mean_sp = None
        self._w_sc = None; self._V_sc = None
        self._w_sp = None; self._V_sp = None
        # MNN map
        self._A = None  # linear map (d x d) from scRNA PCs to spatial PCs

    @staticmethod
    def _cov_eigh(X: np.ndarray, eps: float = 1e-6):
        # X: (n, d) rows = samples
        C = np.cov(X, rowvar=False)
        C = C + eps * np.eye(C.shape[0])
        w, V = np.linalg.eigh(C)
        w = np.maximum(w, eps)
        return w, V

    @staticmethod
    def _softmax_neg_dists(d, T: float):
        T = max(1e-6, float(T))
        w = np.exp(-d / T)
        w = w / (w.sum(axis=1, keepdims=True) + 1e-12)
        return w

    def _align_coral(self, Z_sp: np.ndarray, Z_sc: np.ndarray):
        self._mean_sc = Z_sc.mean(axis=0, keepdims=True)
        self._mean_sp = Z_sp.mean(axis=0, keepdims=True)
        self._w_sc, self._V_sc = self._cov_eigh(Z_sc)
        self._w_sp, self._V_sp = self._cov_eigh(Z_sp)
        # map scRNA to spatial stats
        Z_sc_c = self._whiten_recolor(Z_sc, self._w_sc, self._V_sc, self._w_sp, self._V_sp, self._mean_sc, self._mean_sp)
        Z_sp_c = Z_sp
        return Z_sp_c, Z_sc_c

    @staticmethod
    def _whiten_recolor(X: np.ndarray, w_src, V_src, w_tgt, V_tgt, mean_src, mean_tgt):
        Xc = X - mean_src
        Xw = Xc @ V_src @ np.diag(1.0 / np.sqrt(w_src)) @ V_src.T
        Xr = Xw @ V_tgt @ np.diag(np.sqrt(w_tgt)) @ V_tgt.T
        return Xr + mean_tgt

    def _align_mnn(self, Z_sp: np.ndarray, Z_sc: np.ndarray):
        # Build kNN both ways
        k = self.cfg.mnn_k
        nn_sp = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(Z_sp)
        nn_sc = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(Z_sc)
        d_sc2sp, idx_sc2sp = nn_sp.kneighbors(Z_sc, return_distance=True)   # for each sc cell: k nearest spatial
        d_sp2sc, idx_sp2sc = nn_sc.kneighbors(Z_sp, return_distance=True)   # for each spatial cell: k nearest sc

        # Find mutual pairs
        pairs = []
        for i_sc in range(Z_sc.shape[0]):
            sp_neighbors = set(idx_sc2sp[i_sc])
            # candidates: for each candidate sp, check if i_sc is in its neighbor list
            for j_sp in sp_neighbors:
                if i_sc in idx_sp2sc[j_sp]:
                    pairs.append((i_sc, j_sp))
            if len(pairs) >= self.cfg.mnn_max_pairs:
                break

        if len(pairs) < max(100, self.pca_sp.n_components + 10):
            print(f"[WARN] Few MNN pairs found: {len(pairs)}. Consider increasing --mnn_k or ensuring datasets match cell types.")

        # Solve ridge regression: minimize ||Z_sc A - Z_sp|| on anchor rows
        if len(pairs) == 0:
            # Fallback to identity mapping
            self._A = np.eye(Z_sc.shape[1])
        else:
            I = np.array([p[0] for p in pairs], dtype=int)
            J = np.array([p[1] for p in pairs], dtype=int)
            X = Z_sc[I, :]   # (m, d)
            Y = Z_sp[J, :]   # (m, d)
            lam = self.cfg.ridge
            # Solve (X^T X + lam I) A = X^T Y
            XtX = X.T @ X + lam * np.eye(X.shape[1])
            XtY = X.T @ Y
            self._A = np.linalg.solve(XtX, XtY)  # (d, d)

        Z_sc_c = Z_sc @ self._A
        Z_sp_c = Z_sp
        return Z_sp_c, Z_sc_c

    def fit(self, X_sp_shared: np.ndarray, X_sc_shared: np.ndarray):
        # Optional standardize per gene
        if self.cfg.standardize:
            X_sp_shared = zscore_genes(X_sp_shared, axis=0)
            X_sc_shared = zscore_genes(X_sc_shared, axis=0)

        # PCA in each domain
        Z_sp = self.pca_sp.fit_transform(X_sp_shared)
        Z_sc = self.pca_scrna.fit_transform(X_sc_shared)

        if self.align == "cca":
            if Z_sp.shape[0] != Z_sc.shape[0]:
                raise ValueError("CCA requires paired samples with the same number of rows. Use --align coral or --align mnn.")
            Z_sp_c, Z_sc_c = self.cca.fit_transform(Z_sp, Z_sc)
        elif self.align == "coral":
            Z_sp_c, Z_sc_c = self._align_coral(Z_sp, Z_sc)
        else:  # mnn
            Z_sp_c, Z_sc_c = self._align_mnn(Z_sp, Z_sc)

        # Fit kNN in aligned scRNA space
        self.nn = NearestNeighbors(n_neighbors=self.cfg.knn, algorithm="auto", metric="euclidean")
        self.nn.fit(Z_sc_c)
        self.scrna_latent = Z_sc_c
        return Z_sp_c, Z_sc_c

    def transform_sp(self, X_sp_shared: np.ndarray) -> np.ndarray:
        if self.cfg.standardize:
            X_sp_shared = zscore_genes(X_sp_shared, axis=0)
        Z_sp = self.pca_sp.transform(X_sp_shared)
        if self.align == "cca":
            Z_sp_c = self.cca.transform(Z_sp)
        else:
            Z_sp_c = Z_sp  # coral/mnn target space
        return Z_sp_c

    def transform_sc(self, X_sc_shared: np.ndarray) -> np.ndarray:
        if self.cfg.standardize:
            X_sc_shared = zscore_genes(X_sc_shared, axis=0)
        Z_sc = self.pca_scrna.transform(X_sc_shared)
        if self.align == "cca":
            Z_sc_c = self.cca.transform(Z_sc)
        elif self.align == "coral":
            if self._mean_sc is None:
                raise RuntimeError("Model not fit.")
            Z_sc_c = self._whiten_recolor(Z_sc, self._w_sc, self._V_sc, self._w_sp, self._V_sp, self._mean_sc, self._mean_sp)
        else:  # mnn
            if self._A is None:
                raise RuntimeError("Model not fit.")
            Z_sc_c = Z_sc @ self._A
        return Z_sc_c

    def impute(self, Z_sp_c: np.ndarray, X_sc_full_targets: np.ndarray) -> np.ndarray:
        """
        kNN imputation: for each spatial cell (row in Z_sp_c), find k nearest scRNA cells
        in aligned space, compute softmax-weighted average of scRNA expression (targets).
        """
        assert self.nn is not None, "Call fit() first to build neighbors."
        dists, idxs = self.nn.kneighbors(Z_sp_c, return_distance=True)
        w = self._softmax_neg_dists(dists, self.cfg.temperature)
        X_pred = np.einsum("nk,nkj->nj", w, X_sc_full_targets[idxs, :])
        return X_pred


# ------------------------
# Metrics
# ------------------------

def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if np.allclose(x.std(), 0) or np.allclose(y.std(), 0):
        return 0.0
    r = np.corrcoef(x, y)[0, 1]
    return float(np.nan_to_num(r, nan=0.0))


def per_gene_corr(X_true: np.ndarray, X_pred: np.ndarray) -> np.ndarray:
    ng = X_true.shape[1]
    out = np.zeros(ng, dtype=float)
    for j in range(ng):
        out[j] = safe_pearson(X_true[:, j], X_pred[:, j])
    return out


def per_cell_corr(X_true: np.ndarray, X_pred: np.ndarray) -> np.ndarray:
    nc = X_true.shape[0]
    out = np.zeros(nc, dtype=float)
    for i in range(nc):
        out[i] = safe_pearson(X_true[i, :], X_pred[i, :])
    return out


def fraction_above_threshold(corrs: np.ndarray, thresholds=(0.3, 0.5, 0.95)) -> Dict[str, float]:
    res = {}
    for t in thresholds:
        res[f"frac_r>{t}"] = float(np.mean(corrs > t))
    return res


# ------------------------
# Main benchmarking routines
# ------------------------


def run_lsgo_spage(X_sp: np.ndarray,
                   X_sc: np.ndarray,
                   genes_shared: List[str],
                   mask_frac: float,
                   cfg: SpaGEConfig,
                   seed: int = 0,
                   align: str = "coral",
                   n_hvgs: int = None):
    """
    LSGO: hide a fraction of genes in the spatial dataset, impute them using SpaGE mapping.
    Evaluate only on masked genes.
    """
    set_seed(seed)
    # Determine which genes to hide (by mean expression in spatial data)
    mask = stratified_mask_genes_by_mean(X_sp, mask_frac=mask_frac, seed=seed)  # True => hidden
    keep_mask = ~mask

    # Shared genes indices in the "shared" space 0..len(shared)-1
    shared_idx = np.arange(len(genes_shared))
    fit_genes = shared_idx[keep_mask[shared_idx]]
    eval_genes = shared_idx[mask[shared_idx]]

    model = SpaGEBaseline(cfg, align=align)
    if fit_genes.size < (cfg.n_components + 10 if align == "cca" else 50):
        print("[WARN] Few unmasked shared genes; consider reducing --n_components or mask_frac.")
    # Fit alignment on shared & unmasked genes
    X_sp_fit = X_sp[:, fit_genes]
    X_sc_fit = X_sc[:, fit_genes]
    Z_sp_c, Z_sc_c = model.fit(X_sp_fit, X_sc_fit)

    # Impute masked *shared* genes using kNN in aligned space
    Z_sp_eval = model.transform_sp(X_sp[:, fit_genes])  # same set for neighbors
    X_pred_shared_masked = model.impute(Z_sp_eval, X_sc[:, eval_genes])

    # Evaluate on masked shared genes only (compare on normalized scale)
    X_true_shared_masked = X_sp[:, eval_genes]
    
    gene_corr = per_gene_corr(X_true_shared_masked, X_pred_shared_masked)
    cell_corr = per_cell_corr(X_true_shared_masked, X_pred_shared_masked)
    frac = fraction_above_threshold(gene_corr)

    results = {
        "mode": "LSGO",
        "align": align,
        "n_cells": int(X_sp.shape[0]),
        "n_genes_total": int(X_sp.shape[1]),
        "n_genes_masked_eval": int(eval_genes.size),
        "gene_corr_mean": float(gene_corr.mean() if gene_corr.size else 0.0),
        "gene_corr_median": float(np.median(gene_corr) if gene_corr.size else 0.0),
        "cell_corr_mean": float(cell_corr.mean() if cell_corr.size else 0.0),
        **{k: float(v) for k, v in frac.items()}
    }
    return results, gene_corr, eval_genes, model, X_true_shared_masked, X_pred_shared_masked


def run_x2x_spage(X_sp_shared: np.ndarray,
                  X_sc_shared: np.ndarray,
                  X_sc_all_targets: np.ndarray,
                  cfg: SpaGEConfig,
                  align: str = "coral"):
    """
    Cross-modality (scRNA -> Xenium). Fit on shared genes; impute *target* genes
    (typically genes not measured in Xenium but present in scRNA).
    Evaluate only on genes that *are* measured in Xenium and are in targets (if any).
    """
    model = SpaGEBaseline(cfg, align=align)
    Z_sp_c, Z_sc_c = model.fit(X_sp_shared, X_sc_shared)

    # Predict target genes for Xenium cells
    Z_sp = model.transform_sp(X_sp_shared)
    X_pred_targets = model.impute(Z_sp, X_sc_all_targets)
    return X_pred_targets, model


# ------------------------
# I/O and orchestration
# ------------------------

def load_h5ad_matrix(path: str, max_cells: int, seed: int) -> Tuple[np.ndarray, List[str], List[str]]:
    adata = ad.read_h5ad(path)
    adata = subsample_adata(adata, max_cells, seed)
    adata.var_names = adata.var_names.astype(str).str.lower()
    X = toarray(adata.X)
    cells = list(map(str, adata.obs_names))
    genes = list(map(str, adata.var_names))
    return X, cells, genes

def select_hvg_h5ad(adata: ad.AnnData, n_hvgs: int) -> ad.AnnData:
    """Select top n_hvgs highly variable genes from an AnnData object."""
    sc.pp.highly_variable_genes(adata, n_top_genes=n_hvgs, flavor="seurat_v3", subset=True, inplace=True)
    return adata.var['highly_variable']

def main():
    parser = argparse.ArgumentParser(description="SpaGE-style baseline benchmark for Xenium gene imputation.")
    parser.add_argument("--xenium_h5ad", type=str, required=True, help="Path to Xenium .h5ad (cells x genes).")
    parser.add_argument("--scrna_h5ad", type=str, required=True, help="Path to scRNA .h5ad (cells x genes).")
    parser.add_argument("--mode", type=str, choices=["LSGO", "X2X"], default="LSGO")
    parser.add_argument("--mask_frac", type=float, default=0.3, help="Fraction of genes to mask in LSGO.")
    parser.add_argument("--scale", type=float, default=1e4, help="Library size scale for CPM before log1p.")
    parser.add_argument("--n_components_pca", type=int, default=50)
    parser.add_argument("--n_components", type=int, default=30)
    parser.add_argument("--knn", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--no_zscore", action="store_true", help="Disable gene-wise z-scoring before PCA/alignment.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--align", type=str, choices=["coral", "mnn", "cca"], default="coral", help="Latent alignment method.")
    parser.add_argument("--mnn_k", type=int, default=20, help="k for mutual nearest neighbors (align=mnn).")
    parser.add_argument("--mnn_max_pairs", type=int, default=200000, help="Cap on MNN anchor pairs (align=mnn).")
    parser.add_argument("--ridge", type=float, default=1e-3, help="L2 regularization for MNN linear map.")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--save_imputed", action="store_true", help="Save imputed matrix (npz).")
    parser.add_argument("--max_cells", type=int, default=10000,
                        help="Subsample each dataset to at most this many cells (rows).")
    
    # argparse (add)
    parser.add_argument("--pre_normalized_sc", action="store_true",
                        help="scRNA is already normalize_total(1e4)+log1p; skip script normalization.")
    parser.add_argument("--pre_normalized_sp", action="store_true",
                        help="Spatial is already normalize_total(1e4)+log1p; skip script normalization.")

    parser.add_argument("--n_hvgs", type=int, default=-1,
                        help="Number of highly variable genes to select from scRNA for HVG evaluation.")
    
    parser.add_argument("--hvg_file", type=str, default=None,
                        help="Path to .h5ad file containing highly variable genes to use for evaluation.")
    
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Load data
    X_sp_raw, cells_sp, genes_sp = load_h5ad_matrix(args.xenium_h5ad, args.max_cells, args.seed)
    X_sc_raw, cells_sc, genes_sc = load_h5ad_matrix(args.scrna_h5ad, args.max_cells, args.seed)

    # Normalize both
    if args.pre_normalized_sp:
        X_sp = np.asarray(X_sp_raw, dtype=np.float64)
    else:
        X_sp = log1p_cpm(X_sp_raw, scale=args.scale)

    if args.pre_normalized_sc:
        X_sc = np.asarray(X_sc_raw, dtype=np.float64)
    else:
        X_sc = log1p_cpm(X_sc_raw, scale=args.scale)

    # Intersect genes
    idx_sp, idx_sc, shared_genes = intersect_genes(genes_sp, genes_sc)
    if len(shared_genes) < max(50, (args.n_components + 10 if args.align == "cca" else 50)):
        raise SystemExit(f"Too few shared genes ({len(shared_genes)}).")

    X_sp_shared = X_sp[:, idx_sp]
    X_sc_shared = X_sc[:, idx_sc]


    # Prepare configuration
    cfg = SpaGEConfig(
        n_components_pca=args.n_components_pca,
        n_components=args.n_components,
        knn=args.knn,
        temperature=args.temperature,
        standardize=(not args.no_zscore),
        mnn_k=args.mnn_k,
        mnn_max_pairs=args.mnn_max_pairs,
        ridge=args.ridge
    )
    
    if args.n_hvgs > 0:
        ad_sc = ad.read_h5ad(args.scrna_h5ad)
        ad_sc = subsample_adata(ad_sc, args.max_cells, args.seed)
        sc.pp.highly_variable_genes(ad_sc, n_top_genes=args.n_hvgs, flavor="seurat_v3", inplace=True)

        ad_sc_hvgs = ad_sc[:, ad_sc.var['highly_variable']]
        
        X_sc_hvgs = toarray(ad_sc_hvgs.X)
        
        if args.hvg_file is not None:
            print("Warning: both n_hvgs and hvg_file provided; using hvg_file.")
            print(f"Loading HVGs from file: {args.hvg_file}")
            ad_hvg = ad.read_h5ad(args.hvg_file)
            ad_sc_hvgs = ad_sc[ :, ad_sc.var_names.isin(ad_hvg.var_names)]
            X_sc_hvgs = toarray(ad_sc_hvgs.X)
        
        X_pred_targets, model = run_x2x_spage(
            X_sp_shared=X_sp_shared,
            X_sc_shared=X_sc_shared,
            X_sc_all_targets=X_sc_hvgs,
            cfg=cfg,
            align=args.align
        )
            
        pred_df_hvgs = pd.DataFrame(
            X_pred_targets,
            index=cells_sp,
            columns=[str(g) for g in ad_sc_hvgs.var_names]
        )

        pred_df_hvgs.to_csv(os.path.join(args.out_dir, f"pred_hvgs_{args.align}.csv"))
        print(f"Saved imputed HVG expressions to: {os.path.join(args.out_dir, f'pred_hvgs_{args.align}.csv')}")

    if args.mode == "LSGO":
        results, gene_corr, eval_gene_idx_shared, model, X_true_shared_masked, X_pred_shared_masked = run_lsgo_spage(
            X_sp=X_sp_shared,
            X_sc=X_sc_shared,
            genes_shared=shared_genes,
            mask_frac=args.mask_frac,
            cfg=cfg,
            seed=args.seed,
            align=args.align
        )

        # Save results
        eval_genes_names = [shared_genes[i] for i in eval_gene_idx_shared]
        per_gene_csv = os.path.join(args.out_dir, f"per_gene_corr_LSGO_{args.align}.csv")
        with open(per_gene_csv, "w", encoding="utf-8") as f:
            f.write("gene,pearson_r\n")
            for g, r in zip(eval_genes_names, gene_corr):
                f.write(f"{g},{r:.6f}\n")

        summary_json = os.path.join(args.out_dir, f"summary_LSGO_{args.align}.json")
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        print("=== LSGO Summary ===")
        for k, v in results.items():
            print(f"{k}: {v}")
        print(f"Saved per-gene CSV: {per_gene_csv}")
        print(f"Saved summary JSON: {summary_json}")
        
        
        # Save true & predicted matrices for masked genes
        true_df = pd.DataFrame(
            X_true_shared_masked,
            index=cells_sp,
            columns=[shared_genes[i] for i in eval_gene_idx_shared]
        )
        pred_df = pd.DataFrame(
            X_pred_shared_masked,
            index=cells_sp,
            columns=[shared_genes[i] for i in eval_gene_idx_shared]
        )

        true_path = os.path.join(args.out_dir, f"X_true_masked_{args.align}.csv")
        pred_path = os.path.join(args.out_dir, f"X_pred_masked_{args.align}.csv")

        true_df.to_csv(true_path)
        pred_df.to_csv(pred_path)

        print(f"Saved masked TRUE expression: {true_path}")
        print(f"Saved masked PREDICTED expression: {pred_path}")

    else:
        raise ValueError("Unknown mode.")

if __name__ == "__main__":
    main()
