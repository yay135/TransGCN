import argparse

import anndata as ad
import numpy as np
from scipy import sparse


parser = argparse.ArgumentParser(description="Trim training data")
parser.add_argument(
    "--max_cells",
    type=int,
    default=50000,
    help="Subsample the input to at most this many cells.",
)
parser.add_argument(
    "--n_targets",
    type=int,
    default=2000,
    help="Number of highly variable genes to keep.",
)
parser.add_argument("--seed", type=int, default=42, help="Random seed for subsampling.")
parser.add_argument("--input_file_xe", type=str, required=True, help="Xenium h5ad path.")
parser.add_argument("--input_file_sc", type=str, required=True, help="scRNA h5ad path.")
parser.add_argument(
    "--output_file",
    type=str,
    default=None,
    help="Output h5ad path. Defaults to <input>.trim_<max_cells>_<n_targets>.h5ad.",
)
parser.add_argument(
    "--hard_gene_cap",
    action="store_true",
    help="Keep exactly n_targets HVGs total instead of adding all Xenium-overlap genes back.",
)

args = parser.parse_args()


def subsample_adata(adata: ad.AnnData, max_cells: int, seed: int) -> ad.AnnData:
    if adata.n_obs <= max_cells:
        return adata
    rng = np.random.default_rng(seed)
    idx = rng.choice(adata.n_obs, size=max_cells, replace=False)
    return adata[idx, :].copy()


adata_xe = ad.read_h5ad(args.input_file_xe)
adata_xe.var_names = adata_xe.var_names.astype(str).str.lower()
adata_xe.var_names_make_unique()

adata_sc = ad.read_h5ad(args.input_file_sc)
adata_sc.var_names = adata_sc.var_names.astype(str).str.lower()
adata_sc.var_names_make_unique()
adata_sc = adata_sc[:, ~adata_sc.var_names.duplicated()].copy()
adata_sc = adata_sc[~adata_sc.obs_names.duplicated()].copy()

X = adata_sc.X
if sparse.issparse(X):
    mean = np.asarray(X.mean(axis=0)).ravel()
    mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
else:
    mean = X.mean(axis=0)
    mean_sq = np.square(X).mean(axis=0)
variance = mean_sq - np.square(mean)
top_idx = np.argsort(variance)[::-1][: min(args.n_targets, adata_sc.n_vars)]
hvg_genes = adata_sc.var_names[top_idx].tolist()
common_genes = adata_xe.var_names.intersection(adata_sc.var_names).tolist()

if args.hard_gene_cap:
    selected_genes = hvg_genes[: args.n_targets]
else:
    selected_genes = list(dict.fromkeys(hvg_genes + common_genes))

adata_sc = adata_sc[:, selected_genes].copy()
adata_sc = subsample_adata(adata_sc, max_cells=args.max_cells, seed=args.seed)
adata_sc.var_names_make_unique()

output_file = args.output_file
if output_file is None:
    output_file = args.input_file_sc.replace(
        ".h5ad", f".trim_{args.max_cells}_{args.n_targets}.h5ad"
    )

adata_sc.write_h5ad(output_file)

print("Wrote:", output_file)
print("Shape:", adata_sc.shape)
print("Common with Xenium:", len(adata_xe.var_names.intersection(adata_sc.var_names)))
