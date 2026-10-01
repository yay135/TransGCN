#!/usr/bin/env python3
"""PASTA per-gene imputation using pathway-specific mappings.

Fit mappings on observed genes only, project held-out genes separately, and
average predictions across eligible pathways containing each target gene.
Genes without an eligible pathway are recorded as uncovered, not imputed.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import MiniBatchKMeans

from spatial_compat import drop_invalid_spatial_rows, ensure_sample_groups


def toarray(x) -> np.ndarray:
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)


def ensure_sparse(adata: ad.AnnData) -> ad.AnnData:
    if not sparse.issparse(adata.X):
        adata.X = sparse.csr_matrix(np.asarray(adata.X))
    else:
        adata.X = adata.X.tocsr()
    return adata


def normalize_if_needed(adata: ad.AnnData, pre_normalized: bool) -> None:
    if pre_normalized:
        return
    sc.pp.normalize_total(adata, target_sum=1e4, inplace=True)
    sc.pp.log1p(adata)


def subsample_adata(adata: ad.AnnData, max_cells: int, seed: int) -> ad.AnnData:
    if max_cells <= 0 or adata.n_obs <= max_cells:
        return adata
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(adata.n_obs, size=max_cells, replace=False))
    return adata[idx, :].copy()


def make_unique_lower(adata: ad.AnnData) -> None:
    adata.var_names = [str(g).lower() for g in adata.var_names]
    adata.var_names_make_unique()


def read_pathways(path: str) -> dict[str, list[str]]:
    p = Path(path)
    pathways: dict[str, list[str]] = {}
    if p.suffix.lower() == ".gmt":
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    pathways[parts[0]] = [g.lower() for g in parts[2:] if g]
    else:
        sep = "\t" if p.suffix.lower() in {".tsv", ".txt"} else ","
        df = pd.read_csv(p, sep=sep)
        lower_cols = {c.lower(): c for c in df.columns}
        pathway_col = lower_cols.get("pathway") or lower_cols.get("term") or lower_cols.get("geneset")
        gene_col = lower_cols.get("gene") or lower_cols.get("symbol")
        if pathway_col is None or gene_col is None:
            raise ValueError("Pathway TSV/CSV must contain pathway/gene columns.")
        for name, sub in df.groupby(pathway_col):
            pathways[str(name)] = [str(g).lower() for g in sub[gene_col].dropna()]
    return {k: sorted(set(v)) for k, v in pathways.items() if v}


def stratified_mask_genes_by_mean(X: np.ndarray, mask_frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    means = X.mean(axis=0)
    bins = np.unique(np.quantile(means, [0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    mask = np.zeros(X.shape[1], dtype=bool)
    if bins.size < 2:
        k = max(1, int(round(mask_frac * X.shape[1])))
        mask[rng.choice(X.shape[1], size=k, replace=False)] = True
        return mask
    for lo, hi in zip(bins[:-1], bins[1:]):
        idx = np.where((means >= lo) & (means <= hi))[0]
        if idx.size == 0:
            continue
        k = max(1, int(round(mask_frac * idx.size)))
        mask[rng.choice(idx, size=min(k, idx.size), replace=False)] = True
    return mask


def safe_corr(a: np.ndarray, b: np.ndarray, kind: str) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    if kind == "pearson":
        return float(pearsonr(a, b)[0])
    return float(spearmanr(a, b)[0])


def project_gene_expression(adata_map: ad.AnnData, adata_sc: ad.AnnData,
                            genes: list[str], spatial_names: pd.Index) -> pd.DataFrame:
    """PASTA's M.T @ X projection before its pathway-summing step.

    Align by cell IDs and preserve zero-expression target genes. Unlike
    utils.project_genes, this does not mutate/filter the reference AnnData.
    No scaling by held-out spatial expression is performed.
    """
    if not adata_map.obs_names.is_unique or not adata_sc.obs_names.is_unique:
        raise ValueError("Reference cell IDs must be unique for gene projection.")
    if not adata_map.var_names.is_unique or not spatial_names.is_unique:
        raise ValueError("Spatial cell IDs must be unique for gene projection.")
    if not adata_map.obs_names.isin(adata_sc.obs_names).all():
        raise ValueError("Mapping contains reference cells missing from expression data.")
    if set(adata_map.var_names) != set(spatial_names):
        raise ValueError("Mapping and spatial expression have different cell IDs.")
    expression = adata_sc[adata_map.obs_names, genes].X
    predicted = toarray(adata_map.X.T @ expression)
    if not np.isfinite(predicted).all():
        raise ValueError("PASTA produced non-finite per-gene predictions.")
    return pd.DataFrame(predicted, index=adata_map.var_names, columns=genes).loc[spatial_names]


def choose_sp_celltypes(adata_sp: ad.AnnData, key: str | None, genes_for_clustering: list[str], n_clusters: int, seed: int) -> tuple[pd.Series, str]:
    candidates = (
        "cell_type",
        "celltype",
        "cell_type_major",
        "annotation",
        "cluster",
        "leiden",
        "seurat_clusters",
        "sample",
    )
    if key:
        if key not in adata_sp.obs:
            raise ValueError(f"Spatial cell-type key '{key}' is not present in obs.")
        return adata_sp.obs[key].astype(str), f"obs['{key}']"
    for c in candidates:
        if c in adata_sp.obs and adata_sp.obs[c].nunique(dropna=False) > 1:
            return adata_sp.obs[c].astype(str), f"obs['{c}']"

    X = toarray(adata_sp[:, genes_for_clustering].X)
    k = min(max(2, n_clusters), adata_sp.n_obs)
    labels = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=2048, n_init=10).fit_predict(X)
    return pd.Series(labels.astype(str), index=adata_sp.obs_names), f"MiniBatchKMeans(k={k}) on training genes"


def import_pasta(pasta_repo: str | None):
    if pasta_repo:
        repo = Path(pasta_repo).resolve()
        sys.path.insert(0, str(repo / "pasta"))
    try:
        mapper = importlib.import_module("mapper")
        utils = importlib.import_module("utils")
    except Exception as exc:
        raise SystemExit(
            "Could not import PASTA. Clone https://github.com/rx-li/PASTA and pass "
            "--pasta_repo PATH_TO_CLONE, or install it on PYTHONPATH."
        ) from exc
    return mapper, utils


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PASTA on per-gene LSGO imputation.")
    parser.add_argument("--xenium_h5ad", required=True)
    parser.add_argument("--scrna_h5ad", required=True)
    parser.add_argument("--pathways", required=True, help="GMT or TSV/CSV with pathway/gene columns.")
    parser.add_argument("--pasta_repo", default=None, help="Path to cloned rx-li/PASTA repository.")
    parser.add_argument("--out_dir", default="results_pasta")
    parser.add_argument("--mask_frac", type=float, default=0.16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=0.05)
    parser.add_argument("--ncell_thres", type=int, default=10)
    parser.add_argument("--lambda_1", type=float, default=2.0)
    parser.add_argument("--lambda_2", type=float, default=1.0)
    parser.add_argument("--lambda_3", type=float, default=1.0)
    parser.add_argument("--lambda_4", type=float, default=1.0)
    parser.add_argument("--max_sp_cells", type=int, default=5000)
    parser.add_argument("--max_sc_cells", type=int, default=5000)
    parser.add_argument("--min_train_genes", type=int, default=5)
    parser.add_argument("--min_eval_genes", type=int, default=1,
                        help="Minimum held-out genes in a pathway; one suffices for per-gene output.")
    parser.add_argument("--max_pathways", type=int, default=0)
    parser.add_argument("--sp_celltype_key", default=None)
    parser.add_argument("--kmeans_celltypes", type=int, default=20)
    parser.add_argument("--pre_normalized_sp", action="store_true")
    parser.add_argument("--pre_normalized_sc", action="store_true")
    parser.add_argument("--key_xe", default=None)
    parser.add_argument("--key_sc", default=None)
    args = parser.parse_args()
    if not 0 < args.mask_frac < 1:
        parser.error("--mask_frac must be between 0 and 1.")
    if args.min_train_genes < 1 or args.min_eval_genes < 1:
        parser.error("--min_train_genes and --min_eval_genes must be positive.")

    os.makedirs(args.out_dir, exist_ok=True)
    mapper, _ = import_pasta(args.pasta_repo)

    adata_sp = sc.read_h5ad(args.xenium_h5ad)
    adata_sc = sc.read_h5ad(args.scrna_h5ad)
    adata_sp, _ = drop_invalid_spatial_rows(adata_sp, label=args.xenium_h5ad)
    adata_sc, _ = drop_invalid_spatial_rows(adata_sc, label=args.scrna_h5ad)
    ensure_sample_groups(adata_sp, label=args.xenium_h5ad, sample_key=args.key_xe)
    ensure_sample_groups(adata_sc, label=args.scrna_h5ad, sample_key=args.key_sc)

    adata_sp = subsample_adata(adata_sp, args.max_sp_cells, args.seed)
    adata_sc = subsample_adata(adata_sc, args.max_sc_cells, args.seed + 1)
    normalize_if_needed(adata_sp, args.pre_normalized_sp)
    normalize_if_needed(adata_sc, args.pre_normalized_sc)
    ensure_sparse(adata_sp)
    ensure_sparse(adata_sc)
    make_unique_lower(adata_sp)
    make_unique_lower(adata_sc)

    sp_genes = list(adata_sp.var_names)
    sc_genes = list(adata_sc.var_names)
    shared = sorted(set(sp_genes) & set(sc_genes))
    if len(shared) < args.min_train_genes + args.min_eval_genes:
        raise ValueError(f"Only {len(shared)} shared genes; not enough for pathway LSGO.")

    X_shared = toarray(adata_sp[:, shared].X)
    mask = stratified_mask_genes_by_mean(X_shared, args.mask_frac, args.seed)
    fit_genes = [g for g, keep in zip(shared, ~mask) if keep]
    eval_genes = [g for g, m in zip(shared, mask) if m]
    eval_set = set(eval_genes)
    fit_set = set(fit_genes)

    pathways = read_pathways(args.pathways)
    usable = []
    for name, genes in pathways.items():
        train = sorted(set(genes) & fit_set)
        eval_ = sorted(set(genes) & eval_set)
        if len(train) >= args.min_train_genes and len(eval_) >= args.min_eval_genes:
            usable.append((name, train, eval_))
    if args.max_pathways > 0:
        usable = usable[: args.max_pathways]
    if not usable:
        raise ValueError("No pathway has enough observed training genes and masked eval genes.")

    print(
        f"PASTA LSGO: shared={len(shared)}, fit={len(fit_genes)}, masked={len(eval_genes)}, usable_pathways={len(usable)}",
        flush=True,
    )

    celltypes, celltype_source = choose_sp_celltypes(
        adata_sp, args.sp_celltype_key, fit_genes, args.kmeans_celltypes, args.seed
    )
    coords = pd.DataFrame(adata_sp.obsm["spatial"][:, :2], index=adata_sp.obs_names, columns=["x", "y"])
    print(f"PASTA spatial cell types from {celltype_source}", flush=True)

    prediction_sums = {}
    gene_pathways = {gene: [] for gene in eval_genes}
    fitted_pathways = []

    for i, (pathway, train_genes, eval_pathway_genes) in enumerate(usable, start=1):
        print(f"[{i}/{len(usable)}] {pathway}: train={len(train_genes)} eval={len(eval_pathway_genes)}", flush=True)
        available_fit = [g for g in fit_genes if g in adata_sc.var_names and g in adata_sp.var_names]
        available_train = [g for g in train_genes if g in available_fit]
        if len(available_fit) < args.min_train_genes or len(available_train) < args.min_train_genes:
            print(f"Skipping {pathway}: missing required fit genes after AnnData validation.", flush=True)
            continue
        sc_fit = adata_sc[:, available_fit].copy()
        sp_fit = adata_sp[:, available_fit].copy()
        mapper.pp_adatas(sc_fit, sp_fit, genes=available_fit, gene_to_lowercase=False)
        # PASTA preprocessing can remove all-zero training genes.
        available_train = [g for g in available_train if g in sc_fit.uns["training_genes"]]
        if len(available_train) < args.min_train_genes:
            print(f"Skipping {pathway}: too few nonzero pathway training genes.", flush=True)
            continue
        ad_map = mapper.mapping(
            adata_sc=sc_fit,
            adata_sp=sp_fit,
            pathway_genes=available_train,
            sp_coords=coords,
            sp_celltypes=celltypes,
            ncell_thres=args.ncell_thres,
            device=args.device,
            learning_rate=args.learning_rate,
            num_epochs=args.epochs,
            lambda_1=args.lambda_1,
            lambda_2=args.lambda_2,
            lambda_3=args.lambda_3,
            lambda_4=args.lambda_4,
            random_state=args.seed,
            verbose=False,
        )
        projected = project_gene_expression(ad_map, adata_sc, eval_pathway_genes, adata_sp.obs_names)
        for gene in eval_pathway_genes:
            values = projected[gene].to_numpy(dtype=float)
            if gene not in prediction_sums:
                prediction_sums[gene] = values.copy()
            else:
                prediction_sums[gene] += values
            gene_pathways[gene].append(pathway)
        fitted_pathways.append(pathway)

    predicted_genes = [g for g in eval_genes if gene_pathways[g]]
    if not predicted_genes:
        raise ValueError("No held-out genes could be projected from eligible pathways.")
    true_df = pd.DataFrame(toarray(adata_sp[:, predicted_genes].X),
                           index=adata_sp.obs_names, columns=predicted_genes)
    pred_df = pd.DataFrame({g: prediction_sums[g] / len(gene_pathways[g])
                            for g in predicted_genes}, index=adata_sp.obs_names)
    metrics = []
    for gene in predicted_genes:
        true = true_df[gene].to_numpy()
        pred = pred_df[gene].to_numpy()
        metrics.append(
            {
                "gene": gene,
                "n_pathways": len(gene_pathways[gene]),
                "pearson": safe_corr(true, pred, "pearson"),
                "spearman": safe_corr(true, pred, "spearman"),
                "mse": float(np.mean((true - pred) ** 2)),
                "rmse": float(np.sqrt(np.mean((true - pred) ** 2))),
            }
        )

    metrics_df = pd.DataFrame(metrics)
    true_df.to_csv(os.path.join(args.out_dir, "X_true_masked_pasta.csv"))
    pred_df.to_csv(os.path.join(args.out_dir, "X_pred_masked_pasta.csv"))
    metrics_df.to_csv(os.path.join(args.out_dir, "gene_metrics_pasta.csv"), index=False)
    pd.DataFrame([{"gene": g, "n_pathways": len(gene_pathways[g]),
                   "status": "predicted" if gene_pathways[g] else "no_eligible_pathway",
                   "pathways": json.dumps(gene_pathways[g])}
                  for g in eval_genes]).to_csv(
                      os.path.join(args.out_dir, "gene_pathway_coverage_pasta.csv"), index=False)
    summary = {
        "mode": "LSGO_gene",
        "feature_type": "gene",
        "projection": "pathway-specific mapping.T @ reference expression",
        "overlap_aggregation": "arithmetic mean over eligible pathways containing each gene",
        "n_spatial_cells": int(adata_sp.n_obs),
        "n_scrna_cells": int(adata_sc.n_obs),
        "n_shared_genes": int(len(shared)),
        "n_fit_genes": int(len(fit_genes)),
        "n_masked_genes": int(len(eval_genes)),
        "n_predicted_genes": len(predicted_genes),
        "n_uncovered_genes": len(eval_genes) - len(predicted_genes),
        "n_pathways": len(fitted_pathways),
        "mean_gene_pearson": float(metrics_df["pearson"].mean(skipna=True)),
        "mean_gene_spearman": float(metrics_df["spearman"].mean(skipna=True)),
        "mean_gene_mse": float(metrics_df["mse"].mean(skipna=True)),
        "mean_gene_rmse": float(metrics_df["rmse"].mean(skipna=True)),
        "celltype_source": celltype_source,
        "parameters": vars(args),
    }
    with open(os.path.join(args.out_dir, "summary_LSGO_gene_pasta.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved {len(predicted_genes)} per-gene predictions in {args.out_dir}; "
          f"{len(eval_genes) - len(predicted_genes)} held-out genes have no eligible pathway.", flush=True)


if __name__ == "__main__":
    main()
