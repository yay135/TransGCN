"""
For each .h5ad file:
1) ensure PCA + neighbors + UMAP
2) run Leiden
3) save a UMAP plot colored by Leiden
4) compute silhouette score (on PCA space) and write a CSV summary

Notes:
- Silhouette is computed on adata.obsm["X_pca"][:, :n_pcs_sil] with euclidean distance.
- If the dataset is huge, silhouette can be slow (O(n^2) memory/time). This code
  automatically subsamples up to `silhouette_max_cells` cells for the silhouette only.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import silhouette_score
import scipy.sparse as sp
import matplotlib.pyplot as plt

from sklearn.neighbors import NearestNeighbors

def bar_plot(labels, values, name, errors=None):
  
    y = np.arange(len(labels))

    # -----------------------
    # Global style (journal-safe)
    # -----------------------
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,   # editable text
        "ps.fonttype": 42,
    })

    # -----------------------
    # Figure
    # -----------------------
    fig, ax = plt.subplots(figsize=(3, 3))  # single-column friendly

    bars = ax.barh(
        y,
        values,
        xerr=errors,
        capsize=3,
        height=0.6,
        linewidth=0.8,
        edgecolor="black",
    )

    # -----------------------
    # Axes formatting
    # -----------------------
    ax.set_xlabel("")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 50)
    
    ax.set_title("N cell clusters")
    
    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # -----------------------
    # Value annotations
    # -----------------------
    for rect, v in zip(bars, values):
        ax.text(
            v + 0.02,
            rect.get_y() + rect.get_height() / 2,
            f"{int(v)}",
            va="center",
            ha="left",
            fontsize=9,
        )

    # -----------------------
    # Layout + export
    # -----------------------
    fig.tight_layout()
    fig.savefig(f"{name}", dpi=300)
    plt.show()


def align_adatas_vars_intersection(adatas, copy=True):
    if copy:
        adatas = [a.copy() for a in adatas]

    common = set(adatas[0].var_names)
    for a in adatas[1:]:
        common &= set(a.var_names)

    common = sorted(common)
    return [a[:, common] for a in adatas]


def _project_to_vars(adata, vars):
    """Project adata to given var names (genes)."""
    common_vars = adata.var_names.intersection(vars)
    print(f"Projecting to {len(common_vars)} common vars in org.")
    adata = adata[:, common_vars].copy()
    return adata


def _ensure_pca(adata, n_pcs=50, seed=0):
    if "X_pca" in adata.obsm:
        return   
    
    adata.X = np.clip(adata.X, 0, None)
    sc.tl.pca(adata, n_comps=n_pcs, random_state=seed)
    
def knn_overlap(X1, X2, k=15):
    nn1 = NearestNeighbors(n_neighbors=k+1).fit(X1).kneighbors(return_distance=False)[:, 1:]
    nn2 = NearestNeighbors(n_neighbors=k+1).fit(X2).kneighbors(return_distance=False)[:, 1:]
    overlaps = [len(set(a).intersection(b)) / k for a, b in zip(nn1, nn2)]
    return float(np.mean(overlaps))



def _compute_silhouette_on_pca(
    adata,
    cluster_key: str,
    n_pcs_sil: int = 30,
    silhouette_max_cells: int = 50_000,
    seed: int = 0,
) -> float:
    if "X_pca" not in adata.obsm:
        return np.nan
    if cluster_key not in adata.obs:
        return np.nan

    labels = adata.obs[cluster_key].astype(str).to_numpy()
    n_clusters = len(np.unique(labels))
    if n_clusters <= 1 or n_clusters >= adata.n_obs:
        return np.nan

    Xp = adata.obsm["X_pca"][:, : min(n_pcs_sil, adata.obsm["X_pca"].shape[1])]
    rng = np.random.default_rng(seed)

    # Subsample for silhouette if too large (silhouette can be very expensive)
    if adata.n_obs > silhouette_max_cells:
        idx = rng.choice(adata.n_obs, size=silhouette_max_cells, replace=False)
        Xp = Xp[idx]
        labels = labels[idx]

        # if subsample collapses clusters badly, silhouette may error; handle gracefully
        if len(np.unique(labels)) <= 1:
            return np.nan

    try:
        return float(silhouette_score(Xp, labels, metric="euclidean"))
    except Exception:
        return np.nan


def leiden_plot_and_silhouette(
    h5ad_paths,
    out_dir: str | Path = "figs",
    summary_csv: str | Path = f"leiden_silhouette_summary.csv",
    use_rep: str = "X_pca",
    metric: str = "cosine",
    n_neighbors: int = 30,
    resolution: float = 1.0,
    seed: int = 0,
    cluster_key: str = "leiden",
    n_pcs_if_needed: int = 50,
    n_pcs_sil: int = 30,
    silhouette_max_cells: int = 50_000,
    project_vars=None,
    tag: str = "",
    max_cells: int = 100000,
    
    f_labs = None,
    
    compare_adata = None
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sc.settings.figdir = str(out_dir)

    rows = []
    adatas = []
    for p in map(Path, h5ad_paths):
        print(f"Processing: {p.name}")
        adata = sc.read_h5ad(p)

        if project_vars is not None:
            adata = _project_to_vars(adata, project_vars)
            
        if max_cells is not None and adata.n_obs > max_cells:
            print(f"Subsampling to {max_cells} cells from {adata.n_obs}")
            rng = np.random.default_rng(seed)
            idx = rng.choice(adata.n_obs, size=max_cells, replace=False)
            adata = adata[idx].copy()
        
        # sc.pp.normalize_total(adata, target_sum=1e4)
        # sc.pp.log1p(adata)
        
        sc.pp.scale(adata, max_value=10)   # optional
        
        # Ensure PCA if we plan to use it
        if use_rep == "X_pca":
            _ensure_pca(
                adata,
                n_pcs=n_pcs_if_needed,
                seed=seed,
            )

        # Neighbors + UMAP + Leiden
        sc.pp.neighbors(
            adata,
            n_neighbors=n_neighbors,
            use_rep=use_rep if use_rep in adata.obsm else None,
            metric=metric,
            random_state=seed,
        )
        sc.tl.umap(adata, random_state=seed)
        sc.tl.leiden(
            adata, resolution=resolution, random_state=seed, key_added=cluster_key, 
        )

        # Plot UMAP colored by Leiden
        stem = p.stem
        # fig, ax = plt.subplots(figsize=(3, 3))

        # sc.pl.umap(
        #     adata,
        #     color=[cluster_key],
        #     ax=ax,
        #     show=False,
        #     title=f"{f_labs[stem]}",  # remove title
        #     legend_loc=None,  # remove legend
        #     frameon=True,  # optional: remove axes frame
        # )

        # fig.tight_layout(pad=0)
        # fig.savefig(out_dir / f"{stem}__leiden_umap.png", dpi=300)
        # plt.close(fig)
        
        fig, ax = plt.subplots(figsize=(3, 3))
        
        x = adata.obsm["X_umap"][:, 0]
        y = adata.obsm["X_umap"][:, 1]
        lab = adata.obs[cluster_key].astype(str).to_numpy()

        # map cluster labels to integer codes for coloring
        codes, _ = pd.factorize(lab, sort=True)
        
        plt.rcParams.update({
            "font.size": 12,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        })
        
        xmin = x.min()
        xmax = x.max()
        ymin = y.min()
        ymax = y.max()

        # make limits square (important!)
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        r = 0.5 * max(xmax - xmin, ymax - ymin)

        xlim = (cx - r, cx + r)
        ylim = (cy - r, cy + r)

        ax.scatter(x, y, c=codes, s=3, linewidths=0, cmap="cividis")  # tweak s for density
        ax.set_title(f"{f_labs[stem]}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(None)
        ax.set_ylabel(None)
        ax.set_frame_on(False)
        
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")

        # common in spatial: invert y so it matches image coordinate convention
        ax.invert_yaxis()

        #fig.tight_layout(pad=0)
        fig.savefig(out_dir / f"{stem}__tissue_leiden_umap.png", dpi=300)

        plt.close(fig)

        # Silhouette score on PCA
        sil = _compute_silhouette_on_pca(
            adata,
            cluster_key=cluster_key,
            n_pcs_sil=n_pcs_sil,
            silhouette_max_cells=silhouette_max_cells,
            seed=seed,
        )

        n_clusters = adata.obs[cluster_key].nunique()
        
        ko = None
        # compare umap knn overlap
        if not compare_adata is None:
            ko = knn_overlap(X1=compare_adata.obsm["X_umap"], X2 = adata.obsm["X_umap"])

        rows.append(
            {
                "file": p.name,
                "n_obs": int(adata.n_obs),
                "n_vars": int(adata.n_vars),
                "use_rep": use_rep,
                "metric": metric,
                "n_neighbors": int(n_neighbors),
                "resolution": float(resolution),
                "seed": int(seed),
                "cluster_key": cluster_key,
                "n_clusters": int(n_clusters),
                "silhouette_pca": sil,
                "KNN_overlap": ko,
                "umap_png": str(
                    out_dir / f"umap_{stem}__leiden_umap_{tag}.png"
                ),  # scanpy prefixes with 'umap_'
            }
        )

        adatas.append(adata)
        
        print(f"Done: {p.name}  clusters={n_clusters}  silhouette={sil}")

    df = pd.DataFrame(rows)
    summary_csv = Path(summary_csv.replace(".csv", f"_{tag}.csv"))
    df.to_csv(summary_csv, index=False)
    print(f"Wrote summary: {summary_csv}")
    return df, adatas


if __name__ == "__main__":
    # Example usage
    
    org = ["../GSE205506/Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad"]
    
    files = [
        "../GSE205506/results_transg_multi_edge/pred_selected_genes_transgcn_extend_.._GSE205506_Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad.h5ad",
        "../GSE205506/results_graphst/pred_hvgs_graphst.csv.conformed.h5ad",
        "../GSE205506/results_seurat/pred_hvgs_seurat.csv.conformed.h5ad",
        "../GSE205506/results_spage_mnn/pred_hvgs_mnn.csv.conformed.h5ad",
        "../GSE205506/results_stplus/pred_hvgs_stplus.csv.conformed.h5ad",
        "../GSE205506/results_tangram/pred_hvgs_tangram.csv.conformed.h5ad",
    ]
    
    
    f_labs = {
        "pred_selected_genes_transgcn_extend_.._GSE205506_Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad":"Transgcn",
        "pred_hvgs_graphst.csv.conformed":"GraphST",
        "pred_hvgs_seurat.csv.conformed":"Seurat",
        "pred_hvgs_mnn.csv.conformed":"Spage",
        "pred_hvgs_stplus.csv.conformed":"stPlus",
        "pred_hvgs_tangram.csv.conformed":"Tangram",
        "Xenium_V1_hColon_Cancer_Base_FFPE_outs":"Original"
    }

    tag_org = "original_xe"
    tag = "imputed_xe"
    
    
    adatas = [sc.read_h5ad(f) for f in files]
    common_genes = align_adatas_vars_intersection(adatas, copy=False)[0].var_names
    print(f"Common genes across all datasets: {len(common_genes)}")
    
    
    df_org, adatas = leiden_plot_and_silhouette(
        org,
        out_dir="leiden_benchmarks",
        summary_csv="leiden_benchmarks/silhouette_summary.csv",
        use_rep="X_pca",
        n_pcs_if_needed=30,
        n_neighbors=30,
        resolution=1,
        seed=0,
        silhouette_max_cells=10_000,  # lower if still slow
        tag = tag_org,
        max_cells=10_000,
        f_labs = f_labs
    )
        
    df, _ = leiden_plot_and_silhouette(
        files,
        out_dir="leiden_benchmarks",
        summary_csv="leiden_benchmarks/silhouette_summary.csv",
        use_rep="X_pca",
        n_pcs_if_needed=50,
        n_neighbors=50,
        resolution=1,
        seed=0,
        silhouette_max_cells=10_000,  # lower if still slow
        project_vars=common_genes,
        tag = tag,
        max_cells=10_000,
        
        f_labs = f_labs,
    )
    
    # df_all = pd.concat([df_org, df])
    
    # labels = [f_labs[f] for f in df_all["file"]]
    # path = "leiden_benchmarks/n_clusters_bar.png"
    # bar_plot(labels, df_all["n_clusters"].tolist(), name=path)
    
    
    
