#!/usr/bin/env python

"""
Cluster cells per platform (aggregated across files) and report clustering scores.

- For each platform (CosMx, Xenium, scRNA-seq):
  * Load and concatenate all .h5ad files
  * Preprocess (normalize/log/HVG/PCA)
  * Build kNN graph and run Leiden clustering
  * Compute silhouette score in PCA space
  * Make UMAP with score in the title
"""

import os
import numpy as np
import scanpy as sc
import anndata as ad
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

sc.settings.set_figure_params(figsize=(4, 4), dpi=300)

# ----------------------------------------------------------------------
# 1. EDIT THIS: mapping from platform name -> list of .h5ad files
# ----------------------------------------------------------------------
platform_files = {
    "Lung cancer xenium": [
        "../GSE227136/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_outs.h5ad",
    ],
    
    # "Ovarian cancer visium":[
    #     "../yeh_hgsoc_visium/results_transgcn/X_pred_full_transgcn_extend_.._yeh_hgsoc_visium_visium_conformed.h5ad.h5ad"
    # ],
    
    "Ovarian cancer CosMx": ["../yeh_hgsoc/cosmx_ovary.h5ad"],
    
    "Breast Cancer scRNA-seq": [
       "../Human_Breast_Cancer/scRNAseq_with_inferred_coords.trim_50000_2000.h5ad",
    ],
    
    "Ovarian cancer visium":[
        "../yeh_hgsoc_visium/visium_conformed.h5ad"
    ],
    
   
}

# Output directory for figures
output_dir = "cluster_plots"
os.makedirs(output_dir, exist_ok=True)


# ----------------------------------------------------------------------
# 2. Helper functions
# ----------------------------------------------------------------------
def load_and_concat_h5ads(file_list, join="inner"):
    """
    Load multiple .h5ad files and concatenate along cells.
    Uses 'join' to define how to handle different gene sets:
      - 'inner': keep only shared genes
      - 'outer': union of genes (missing values filled with 0)
    """
    if not file_list:
        return None

    adatas = []
    for f in file_list:
        print(f"  Reading {f}")
        adata = sc.read_h5ad(f)
        adatas.append(adata)

    if len(adatas) == 1:
        return adatas[0]

    print(f"  Concatenating {len(adatas)} AnnData objects (join='{join}')")
    adata_concat = ad.concat(adatas, axis=0, join=join)
    return adata_concat


def subsample_adata(adata, n_cells=50000, random_state=0):
    """
    Subsample cells from an AnnData object.
    If n_cells > total cells, returns the original adata.
    """
    if adata.n_obs <= n_cells:
        return adata.copy()

    np.random.seed(random_state)
    idx = np.random.choice(adata.n_obs, n_cells, replace=False)
    return adata[idx].copy()


def preprocess_and_cluster(adata, n_pcs=30, resolution=0.5, normalize=False):
    """
    Standard Scanpy pipeline:
    - Normalize per cell
    - log1p transform
    - HVG selection
    - Scale
    - PCA
    - Neighbors
    - Leiden
    - UMAP
    """
    if normalize:
      # If data are already log-normalized, you may want to comment out
      # normalize_total/log1p and adjust accordingly.
      sc.pp.normalize_total(adata, target_sum=1e4)
      sc.pp.log1p(adata)

    sc.pp.highly_variable_genes(
        adata, flavor="seurat_v3", n_top_genes=2000, subset=True
    )

    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=n_pcs, svd_solver="arpack")
    
    adata = subsample_adata(adata, n_cells=1000)
    
    sc.pp.neighbors(adata, n_pcs=n_pcs)
    sc.tl.leiden(adata, resolution=resolution, key_added="leiden")
    sc.tl.umap(adata)

    return adata


def compute_silhouette(adata, embedding_key="X_pca", labels_key="leiden"):
    """
    Compute silhouette score in the space given by `embedding_key`
    (default: PCA coordinates).
    """
    X = adata.obsm[embedding_key]
    labels = adata.obs[labels_key].astype(str).values
    unique_labels = np.unique(labels)

    if len(unique_labels) < 2:
        print("  Only one cluster found; silhouette is undefined.")
        return np.nan

    score = silhouette_score(X, labels)
    return score


def plot_umap_with_score(adata, platform_name, score, outdir, width=4, height=4,
                         title_size=15,
                         legend_size=12,
                         tick_size=12):
    """
    Save a UMAP plot colored by Leiden clusters,
    with silhouette score in the title.
    """
    title = f"{platform_name}"
    
    plt.figure(figsize=(width, height))
    
    plt.rcParams.update({
        "axes.titlesize": title_size,
        "legend.fontsize": legend_size,
        "xtick.labelsize": tick_size,
        "ytick.labelsize": tick_size,
        "axes.labelsize": tick_size,
    })

    sc.pl.umap(adata, color="leiden", legend_loc=None, title=title, show=False)

    fname = os.path.join(outdir, f"umap_{platform_name.replace(' ', '_')}.png")
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved UMAP to: {fname}")


# ----------------------------------------------------------------------
# 3. Main loop over platforms
# ----------------------------------------------------------------------
def main():
    for platform, files in platform_files.items():
        print(f"\n=== Processing platform: {platform} ===")

        if not files:
            print("  No files specified for this platform; skipping.")
            continue

        adata = load_and_concat_h5ads(files, join="inner")
        if adata is None or adata.n_obs == 0:
            print("  No cells found; skipping.")
            continue

        print(f"  Aggregated shape: {adata.n_obs} cells × {adata.n_vars} genes")

        # Preprocess and cluster
        adata = preprocess_and_cluster(adata, n_pcs=30, resolution=0.5, normalize=platform=="Xenium")

        # Compute clustering score
        score = compute_silhouette(adata, embedding_key="X_pca", labels_key="leiden")

        n_clusters = adata.obs["leiden"].nunique()
        print(
            f"  Platform: {platform}\n"
            f"    n_cells   = {adata.n_obs}\n"
            f"    n_genes   = {adata.n_vars}\n"
            f"    n_clusters= {n_clusters}\n"
            f"    silhouette= {score:.4f}"
        )

        # Plot UMAP with score in title
        plot_umap_with_score(adata, platform, score, output_dir)


if __name__ == "__main__":
    main()
