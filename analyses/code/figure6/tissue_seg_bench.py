from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
import scipy.sparse as sp

import pynndescent

sc.settings.n_jobs = 20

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


def _get_spatial_basis(adata):
    """Return (basis_key, coords ndarray) for spatial coordinates, or (None, None)."""
    if "spatial" in adata.obsm:
        X = adata.obsm["spatial"]
        return "spatial", X
    if "X_spatial" in adata.obsm:
        X = adata.obsm["X_spatial"]
        return "X_spatial", X
    return None, None


def spatial_neighbor_agreement_from_obs(
    adata,
    cluster_key: str,
    x_col: str = "spatial_x",
    y_col: str = "spatial_y",
    k: int = 10,
) -> float:
    X = adata.obs[[x_col, y_col]].to_numpy()
    lab = adata.obs[cluster_key].astype(str).to_numpy()
    if len(np.unique(lab)) <= 1:
        return np.nan

    nn = NearestNeighbors(n_neighbors=min(k + 1, X.shape[0]), metric="euclidean").fit(X)
    idx = nn.kneighbors(return_distance=False)[:, 1:]  # drop self

    # agreement over all directed edges i->j
    agree = (lab[:, None] == lab[idx]).mean()
    return float(agree)


def _ensure_pca(adata, n_pcs=20, seed=0):
    if "X_pca" in adata.obsm:
        return
    sc.tl.pca(adata, n_comps=n_pcs, random_state=seed)


def _silhouette(X, labels, max_cells=50_000, seed=0) -> float:
    """Silhouette with safe subsampling (silhouette can be O(n^2))."""
    labels = labels.astype(str)
    n = X.shape[0]
    k = len(np.unique(labels))
    if k <= 1 or k >= n:
        return np.nan

    rng = np.random.default_rng(seed)
    if n > max_cells:
        idx = rng.choice(n, size=max_cells, replace=False)
        X = X[idx]
        labels = labels[idx]
        if len(np.unique(labels)) <= 1:
            return np.nan

    try:
        return float(silhouette_score(X, labels, metric="euclidean"))
    except Exception:
        return np.nan


def tissue_segmentation_leiden_batch(
    h5ad_paths,
    out_dir="figs_tissue",
    summary_csv="tissue_segmentation_summary.csv",
    # clustering graph settings (gene-expression / latent)
    use_rep="X_pca",
    n_neighbors=15,
    resolution=1.0,
    metric="cosine",
    seed=0,
    cluster_key="leiden_tissue",
    # PCA settings if needed
    n_pcs_if_needed=50,
    # silhouette settings
    n_pcs_sil=30,
    silhouette_max_cells=50_000,
    project_vars=None,
    tag: str = "",
    max_cells: int = None,
    f_labs=None,
    return_labels=False,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    label_list = []

    for p in map(Path, h5ad_paths):
        adata = sc.read_h5ad(p)
        stem = p.stem

        if project_vars is not None:
            adata = _project_to_vars(adata, project_vars)

        # sc.pp.normalize_total(adata, target_sum=1e4)
        # sc.pp.log1p(adata)

        sc.pp.scale(adata, max_value=10)  # optional

        # Ensure PCA if needed
        print("PCA ...")
        if use_rep == "X_pca":
            _ensure_pca(
                adata,
                n_pcs=n_pcs_if_needed,
                seed=seed,
            )

        # Build neighbors graph on chosen rep (gene expression / latent)
        print("Neighbors ...")
        sc.pp.neighbors(
            adata,
            n_neighbors=n_neighbors,
            use_rep=use_rep,
            metric=metric,
            random_state=seed,
        )
        print("leiden ...")
        sc.tl.leiden(
            adata, resolution=resolution, random_state=seed, key_added=cluster_key, flavor="igraph"
        )

        labels = adata.obs[cluster_key].to_numpy()
        label_list.append({cid: labels[i] for i, cid in enumerate(adata.obs_names)})
        
        if max_cells is not None and adata.n_obs > max_cells:
            print(f"Subsampling to {max_cells} cells from {adata.n_obs}")
            rng = np.random.default_rng(seed)
            idx = rng.choice(adata.n_obs, size=max_cells, replace=False)
            adata = adata[idx].copy()

        # SPATIAL AGrEEMENT
        spatial_agree = spatial_neighbor_agreement_from_obs(adata, cluster_key, k=10)

        # --- silhouettes ---
        # sil_pca = np.nan
        # if "X_pca" in adata.obsm:
        #     Xp = adata.obsm["X_pca"][:, : min(n_pcs_sil, adata.obsm["X_pca"].shape[1])]
        #     sil_pca = _silhouette(Xp, labels, max_cells=silhouette_max_cells, seed=seed)

        # sil_spatial = np.nan
        # basis, Xs = _get_spatial_basis(adata)
        # if Xs is not None and Xs.shape[1] >= 2:
        #     sil_spatial = _silhouette(
        #         Xs[:, :2], labels, max_cells=silhouette_max_cells, seed=seed
        #     )

        # --- plot spatial segmentation (3x3, no title, no legend) ---
        # Use sc.pl.spatial if Visium metadata exists, otherwise plot embedding on coords.

        print("plotting ...")
        fig, ax = plt.subplots(figsize=(3, 3))

        x = adata.obs["spatial_x"].to_numpy()
        y = adata.obs["spatial_y"].to_numpy()
        lab = adata.obs[cluster_key].astype(str).to_numpy()

        codes, _ = pd.factorize(lab, sort=True)

        plt.rcParams.update(
            {
                "font.size": 12,
                "axes.titlesize": 12,
                "axes.labelsize": 10,
                "xtick.labelsize": 10,
                "ytick.labelsize": 10,
            }
        )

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

        ax.scatter(x, y, c=codes, s=3, linewidths=0)  # tweak s for density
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

        # fig.tight_layout(pad=0)
        fig.savefig(out_dir / f"{stem}__tissue_leiden_spatial.png", dpi=300)

        plt.close(fig)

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
                "n_clusters": int(pd.Series(labels).nunique()),
                # "silhouette_spatial": sil_spatial,
                # "silhouette_pca": sil_pca,
                "spatial_agreement": spatial_agree,
                "spatial_png": str(
                    out_dir / f"{stem}__tissue_leiden_spatial_{tag}.png"
                ),
            }
        )

        print(
            f"Done: {p.name} | clusters={rows[-1]['n_clusters']} "
        )

    df = pd.DataFrame(rows)
    summary_csv = Path(summary_csv.replace(".csv", f"_{tag}.csv"))
    df.to_csv(summary_csv, index=False)
    print(f"Wrote summary: {summary_csv}")

    if return_labels:
        return df, label_list
    return df


if __name__ == "__main__":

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
        "pred_selected_genes_transgcn_extend_.._GSE205506_Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad": "Transgcn",
        "pred_hvgs_graphst.csv.conformed": "GraphST",
        "pred_hvgs_seurat.csv.conformed": "Seurat",
        "pred_hvgs_mnn.csv.conformed": "Spage",
        "pred_hvgs_stplus.csv.conformed": "stPlus",
        "pred_hvgs_tangram.csv.conformed": "Tangram",
        "Xenium_V1_hColon_Cancer_Base_FFPE_outs": "Original Xenium",
    }

    tag_org = "original_xe"
    tag = "imputed_xe"

    adatas = [sc.read_h5ad(f) for f in files]
    common_genes = align_adatas_vars_intersection(adatas, copy=False)[0].var_names
    print(f"Common genes across all datasets: {len(common_genes)}")

    df, org_labels = tissue_segmentation_leiden_batch(
        org,
        out_dir="figs_tissue",
        summary_csv="figs_tissue/tissue_segmentation_summary.csv",
        n_neighbors=30,
        resolution=0.8,
        use_rep="X_pca",
        n_pcs_if_needed=30,
        seed=0,
        silhouette_max_cells=10_000,
        max_cells=10_000,
        tag=tag_org,
        return_labels=True,
        f_labs=f_labs,
    )

    org_labels = org_labels[0]

    df, label_list = tissue_segmentation_leiden_batch(
        files,
        out_dir="figs_tissue",
        summary_csv="figs_tissue/tissue_segmentation_summary.csv",
        n_neighbors=50,
        resolution=0.8,
        use_rep="X_pca",
        n_pcs_if_needed=50,
        seed=0,
        silhouette_max_cells=10_000,
        max_cells=10_000,
        project_vars=common_genes,
        return_labels=True,
        tag=tag,
        f_labs=f_labs,
    )

    from sklearn.metrics import adjusted_rand_score

    aris = []
    for labels in label_list:
        common_cells = set(np.intersect1d(list(org_labels.keys()), list(labels.keys())))
        print(f"common cells: {len(common_cells)}")
        labels = [labels[cid] for cid in labels if cid in common_cells]
        org_labs = [org_labels[cid] for cid in org_labels if cid in common_cells]

        ari = adjusted_rand_score(labels, org_labs)
        print("ARI =", ari)
        aris.append(ari)

    df["ARI"] = aris

    df.to_csv("figs_tissue/tissue_segmentation_summary_with_ari.csv", index=False)
