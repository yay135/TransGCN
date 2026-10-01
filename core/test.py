#!/usr/bin/env python
# coding: utf-8


from spatial_set_transformer_mem_efficient import *

import pandas as pd
import scanpy as sc
import anndata as ad
import numpy as np
import scipy.sparse as sp
import argparse
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix, issparse
from spatial_compat import drop_invalid_spatial_rows, ensure_sample_groups, ensure_spatial_format

try:
    ad.settings.allow_write_nullable_strings = True
except AttributeError:
    pass


torch.set_num_threads(16)

def reverse_standard_scale_B_with_fallback(
    vc,                 # (n_cells, n_genes_B) scaled values
    genes_b,            # length n_genes_B
    genes_a,            # length n_genes_A
    mean_a,             # (n_genes_A,) or (1, n_genes_A)
    std_a,              # (n_genes_A,) or (1, n_genes_A)
    eps=1e-12,
    fallback="global",  # "global" | "median" | "identity" | "zero"
    inplace=False,
):
    """
    Reverse standard scaling for genes in B.
    - If gene in A: use its own mean/std (exact inverse).
    - If gene not in A: use fallback strategy.

    Returns
    -------
    vc_out : np.ndarray
    mask_known : bool array (len genes_b) True if gene had mean/std in A
    """

    vc_out = vc if inplace else np.array(vc, copy=True)

    genes_b = list(genes_b)
    mean_a = np.asarray(mean_a).reshape(-1)
    std_a  = np.asarray(std_a).reshape(-1)

    idx_a = {g: i for i, g in enumerate(genes_a)}

    nB = len(genes_b)
    mask_known = np.zeros(nB, dtype=bool)
    a_idx_for_b = np.full(nB, -1, dtype=int)

    for j, g in enumerate(genes_b):
        i = idx_a.get(g, -1)
        if i != -1:
            mask_known[j] = True
            a_idx_for_b[j] = i

    # --- exact reverse for known genes ---
    if mask_known.any():
        iA = a_idx_for_b[mask_known]
        vc_out[:, mask_known] = vc_out[:, mask_known] * (std_a[iA][None, :] + eps) + mean_a[iA][None, :]

    # --- fallback for unknown genes ---
    if (~mask_known).any():
        if fallback == "identity":
            # do nothing
            pass

        elif fallback == "zero":
            vc_out[:, ~mask_known] = 0.0

        elif fallback == "median":
            mu = float(np.median(mean_a))
            sd = float(np.median(std_a))
            vc_out[:, ~mask_known] = vc_out[:, ~mask_known] * (sd + eps) + mu

        elif fallback == "global":
            # Learn a global affine map from the known genes:
            # unscaled ≈ alpha * scaled + beta
            # Then apply that alpha/beta to unknown genes.
            # This often tracks your training scaling better than median.
            if not mask_known.any():
                # no anchors -> fall back to median
                mu = float(np.median(mean_a))
                sd = float(np.median(std_a))
                vc_out[:, ~mask_known] = vc_out[:, ~mask_known] * (sd + eps) + mu
            else:
                Xs = vc[:, mask_known].ravel()
                Xu = vc_out[:, mask_known].ravel()  # already unscaled

                m = np.isfinite(Xs) & np.isfinite(Xu)
                Xs = Xs[m]; Xu = Xu[m]

                # robust-ish least squares (simple; good enough usually)
                # alpha = cov(Xs,Xu)/var(Xs), beta = mean(Xu)-alpha*mean(Xs)
                var = np.var(Xs)
                if var < 1e-20:
                    # degenerate -> median fallback
                    mu = float(np.median(mean_a))
                    sd = float(np.median(std_a))
                    vc_out[:, ~mask_known] = vc_out[:, ~mask_known] * (sd + eps) + mu
                else:
                    alpha = float(np.cov(Xs, Xu, bias=True)[0, 1] / var)
                    beta  = float(np.mean(Xu) - alpha * np.mean(Xs))
                    vc_out[:, ~mask_known] = vc_out[:, ~mask_known] * alpha + beta

        else:
            raise ValueError("fallback must be one of: 'global', 'median', 'identity', 'zero'")

    return vc_out, mask_known


def convert_to_numpy_array_if_sparse(matrix):
    """
    Converts a scipy.sparse.csr_matrix to a numpy.ndarray if the input is a CSR matrix.
    Otherwise, it returns the input as is.

    Args:
        matrix: The input matrix, which can be a numpy.ndarray or a scipy.sparse.csr_matrix.

    Returns:
        A numpy.ndarray representation of the input matrix.
    """
    if issparse(matrix):
        return matrix.toarray()
    else:
        return matrix


parser = argparse.ArgumentParser(description="Run test for a trained model.")
parser.add_argument(
    "--model_path", type=str, required=True, help="Path to the trained model file."
)
parser.add_argument(
    "--predictor_file", type=str, required=True, help="Path to the predictor h5ad file."
)
parser.add_argument(
    "--predicted_file", type=str, required=True, help="Path to the predicted h5ad file."
)
parser.add_argument(
    "--xenium_h5ad", type=str, required=True, help="Path to the Xenium h5ad file."
)
parser.add_argument(
    "--n_sample", type=int, default=-1, help="reduced xenium size."
)
parser.add_argument(
    "--edge_file", type=str, required=True, help="Path to the gene edge index file."
)
parser.add_argument(
    "--pre_normalized", action="store_true", help="Indicate if data is pre-normalized."
)
parser.add_argument(
    "--out_dir", type=str, required=True, help="Output directory for results."
)

parser.add_argument(
    "--output_variance", action="store_true", help="Whether to output prediction variance from MC dropout."
)
parser.add_argument(
    "--mode",
    type=str,
    choices=["LSGO", "X2X"],
    default="X2X",
    help="Output mode. LSGO saves paired masked-gene CSVs; X2X saves an extended Xenium h5ad.",
)
parser.add_argument(
    "--max_cluster_size",
    type=int,
    default=128,
    help="Maximum cluster size for sampling.",
)
parser.add_argument(
    "--device",
    type=str,
    default="cpu",
    help="Device to use for computation (e.g., 'cpu', 'cuda:0').",
)
parser.add_argument(
    "--n_sample_scale",
    default=3,
    type=int,
    help="scale of the number of samples to generate.",
)
parser.add_argument(
    "--n_highly_variable",
    default=-1,
    type=int,
)

parser.add_argument(
    "--key_xe",
    default=None,
    help="Optional obs column or comma-separated columns used to group spatial neighborhoods.",
)
parser.add_argument("--seed", type=int, default=42, help="Random seed for spatial sampling and MC dropout.")


args = parser.parse_args()

np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

if not os.path.exists(args.out_dir):
    os.makedirs(args.out_dir, exist_ok=True)

adata_small = ad.read_h5ad(args.predictor_file)
adata_large = ad.read_h5ad(args.predicted_file)
gene_names = adata_large.var_names

n_predictor = adata_small.shape[1]
n_predicted = adata_large.shape[1]



print("n_predictor:", n_predictor, "n_predicted:", n_predicted)



adata_path = args.xenium_h5ad
adata = ad.read_h5ad(adata_path)
adata, _ = drop_invalid_spatial_rows(adata, label=args.xenium_h5ad)
ensure_sample_groups(adata, label=args.xenium_h5ad, sample_key=args.key_xe)

if args.n_highly_variable > 0:
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=args.n_highly_variable,
        flavor="seurat_v3",
        subset=True,
        inplace=True,
    )
    adata = adata[:, adata.var["highly_variable"]].copy()

if args.n_sample > 0:
    if args.n_sample < adata.shape[0]:
        adata = adata[np.random.choice(adata.shape[0], args.n_sample, replace=False), :]

adata.var_names = adata.var_names.str.lower()


if not args.pre_normalized:
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)


def min_max_scale(arr):
    min_val = np.min(arr, axis=0)
    max_val = np.max(arr, axis=0)

    range_vals = max_val - min_val

    range_vals[range_vals == 0] = 1.0

    return (arr - min_val) / (range_vals)


def standard_scale(X, axis=0, eps=1e-12, return_scaled_only=False):
    """
    Standardize (z-score normalize) a NumPy array.

    Parameters
    ----------
    X : np.ndarray
        Input array.
    axis : int, default=0
        Axis along which to compute mean and std (0 = per column, 1 = per row).
    eps : float, default=1e-12
        Small value to prevent division by zero.

    Returns
    -------
    X_scaled : np.ndarray
        Standardized array with mean 0 and std 1 per feature.
    mean : np.ndarray
        Mean used for scaling.
    std : np.ndarray
        Standard deviation used for scaling.
    """
    mean = X.mean(axis=axis, keepdims=True)
    std = X.std(axis=axis, keepdims=True)
    X_scaled = (X - mean) / (std + eps)
    if not return_scaled_only:
        return X_scaled, mean, std
    else:
        return X_scaled

adata_cpy = adata.copy()

adata.X, mean, std = standard_scale(convert_to_numpy_array_if_sparse(adata.X), return_scaled_only=False)

adata.X = sp.csr_matrix(
    adata.X
)

standardized_genes = adata.var_names.to_numpy()

imputed_genes = ad.read_h5ad(args.predicted_file).var_names.to_numpy()

device = args.device
max_cluster_size = args.max_cluster_size
# mask_ratio = 0.2

model_path = args.model_path
model = SparseGeneCompletionModel(
    max_cluster_size,
    n_genes_in_short=n_predictor,
    n_genes_in_long=n_predictor + n_predicted,
    n_genes_out=n_predicted,
)
model = model.to(device)

checkpoint = torch.load(model_path, map_location="cpu")
model.load_state_dict(checkpoint["model_state_dict"])

gene_edge = torch.load(args.edge_file)


def align_adata_vars(adata_a, adata_b):
    # Get common genes and the target gene list (adata_b.var_names)
    genes_b = adata_b.var_names
    genes_a = adata_a.var_names

    # Create an empty matrix with the same shape as adata_b
    X_new = np.zeros((adata_a.n_obs, len(genes_b)), dtype=adata_a.X.dtype)

    # If sparse, use lil_matrix for efficiency
    if sp.issparse(adata_a.X):
        X_new = sp.csr_matrix(X_new)

    # Find matching genes
    gene_mask = genes_b.isin(genes_a)
    matching_genes = genes_b[gene_mask]
    # Get index positions
    idx_a = adata_a.var_names.get_indexer(matching_genes)
    idx_b = np.where(gene_mask)[0]

    # Copy matched gene values from adata_a to X_new
    X_new[:, idx_b] = adata_a.X[:, idx_a]

    # Build new AnnData object
    adata_a_aligned = ad.AnnData(
        X=X_new.tocsr() if sp.issparse(X_new) else X_new,
        obs=adata_a.obs.copy(),
        var=adata_b.var.copy(),
    )
    return adata_a_aligned


def mc_dropout_predict(model, x1, x2, x3, T=50):
    model.train()  # important: keeps dropout active

    preds = []

    with torch.no_grad():
        for _ in range(T):
            preds.append(model(x1, x2, x3).squeeze().cpu().numpy())

    preds = np.stack(preds)

    mean = preds.mean(axis=0)
    variance = preds.var(axis=0)

    return mean, variance + 1e6


adata_out = align_adata_vars(adata, adata_large)
adata_in = align_adata_vars(adata, adata_small)
adata_in_cpy = align_adata_vars(adata_cpy, adata_small)

loss_mask = np.sum(convert_to_numpy_array_if_sparse(adata_out.X), axis=0) != 0
_, coords = ensure_spatial_format(adata_in, label=args.xenium_h5ad)
ensure_sample_groups(adata_in, label=f"{args.xenium_h5ad} aligned predictor", sample_key="sample")
ensure_sample_groups(adata_out, label=f"{args.xenium_h5ad} aligned predicted", sample_key="sample")


sample_size = adata_in.shape[0]

trues, vars, outs, ids = [], [], [], []
for sample_id in adata_in.obs["sample"].unique():
    group_mask = np.asarray(adata_in.obs["sample"] == sample_id)
    group_size = int(group_mask.sum())
    max_cluster_size_sample = min(max_cluster_size, group_size)
    if max_cluster_size_sample == 0:
        continue

    group_indices = np.flatnonzero(group_mask)
    group_coords = coords[group_indices]
    nbrs = NearestNeighbors(n_neighbors=max_cluster_size_sample, algorithm="auto").fit(group_coords)

    n_samples = args.n_sample_scale * group_size // max_cluster_size_sample
    print(
        f"Testing {n_samples} samples for {sample_id} "
        f"(n_sample_scale={args.n_sample_scale}, sample_size={group_size}, "
        f"max_cluster_size_sample={max_cluster_size_sample})",
        flush=True,
    )
    for _ in tqdm(range(n_samples)):
        x, y = group_coords[np.random.randint(0, len(group_coords))]
        distances, local_indices = nbrs.kneighbors([[x, y]], n_neighbors=max_cluster_size_sample)
        indices = group_indices[local_indices[0]]

        sample = convert_to_numpy_array_if_sparse(adata_in.X[indices])
        sample_out = convert_to_numpy_array_if_sparse(adata_out.X[indices])

        cell_ids = adata.obs_names[indices]
        real_len = len(cell_ids)

        if len(sample) != max_cluster_size:
            sample = np.pad(sample, ((0, max_cluster_size - len(sample)), (0, 0)), "constant", constant_values=0)
            sample_out = np.pad(sample_out, ((0, max_cluster_size - len(sample_out)), (0, 0)), "constant", constant_values=0)

        sample_large = np.concatenate(
            (sample, np.zeros((len(sample), n_predicted)) - 1), axis=1
        )

        X_short = torch.tensor(sample, dtype=torch.float, device=device).unsqueeze(0)
        X_large = torch.tensor(sample_large, dtype=torch.float, device=device).unsqueeze(0)

        gene_edge = gene_edge.to(device)
        X_short = X_short.to(device)
        X_large = X_large.to(device)
        model.eval()
        with torch.no_grad():
            if args.output_variance:
                out, var = mc_dropout_predict(model, X_short, X_large, gene_edge)
                pred_var = var
            else:
                out = model(X_short, X_large, gene_edge).squeeze().cpu().numpy()
                pred_var = np.zeros_like(out) - 1
        outs.append(out[:real_len])
        trues.append(sample_out[:real_len])
        vars.append(pred_var[:real_len])
        ids.extend(cell_ids)

print("Concatenating outputs...")
out_mat = np.concatenate(outs)
true_mat = np.concatenate(trues)
var_mat = np.concatenate(vars)
extend_target = args.xenium_h5ad.replace("/", "_").replace("\\", "_")


if args.mode == "X2X":
    ids_arr = np.asarray(ids)
    unique_ids, inv = np.unique(ids_arr, return_inverse=True)  # preserves sorted order

    # sort rows by group
    order = np.argsort(inv)
    inv_s = inv[order]
    X = out_mat[order]
    X_var = var_mat[order]

    # find group boundaries
    starts = np.r_[0, np.flatnonzero(inv_s[1:] != inv_s[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(inv_s)])

    # sum per group then divide
    sums = np.add.reduceat(X, starts, axis=0)
    out_mat_u = sums / counts[:, None]
    
    X_var_sums = np.add.reduceat(X_var, starts, axis=0)
    var_mat_u = X_var_sums / counts[:, None]
    
    # unique_ids = np.unique(np.array(ids))
    
    # out_mat_u = np.vstack(
    #     [
    #         out_mat[[i for i, cid in enumerate(ids) if cid == uid]].mean(axis=0)
    #         for uid in unique_ids
    #     ]
    # )
        
    adata_in_cpy = adata_in_cpy[[np.where(adata_in_cpy.obs_names == uid)[0][0] for uid in unique_ids], :]
    adata_in_cpy.write_h5ad(os.path.join(args.out_dir, f"X_input_transgcn_extend_{extend_target}.h5ad"))
        
    out_mat_u = reverse_standard_scale_B_with_fallback(
        out_mat_u,
        imputed_genes,
        standardized_genes,
        mean,
        std,
        fallback="global",
        inplace=False,
    )[0]

    if args.mode == "X2X":
        print("Saving X2X extended Xenium h5ad...")
        full_out_mat = np.concatenate((convert_to_numpy_array_if_sparse(adata_in_cpy.X), out_mat_u), axis=1)
    
        full_out_mat_adata = ad.AnnData(X=full_out_mat,obs=adata_in_cpy.obs.copy(),var=pd.concat([adata_in_cpy.var.copy(), adata_out.var.copy()]))
        full_out_mat_adata.write_h5ad(os.path.join(args.out_dir, f"transgcn_x2x_{extend_target}.extend.h5ad"))
        
        if args.output_variance:
            var_mat_adata = ad.AnnData(X=var_mat_u, obs=adata_in_cpy.obs.copy(), var=adata_out.var.copy())
            var_mat_adata.write_h5ad(os.path.join(args.out_dir, f"transgcn_x2x_imputed_variance_{extend_target}.h5ad"))
    
else:
    print("Saving LSGO masked genes...")
    gene_names_ = gene_names[loss_mask]
    out_mat = out_mat[:, loss_mask]
    true_mat = true_mat[:, loss_mask]

    true_df = pd.DataFrame(true_mat, index=ids, columns=gene_names_)
    true_df = true_df.loc[~true_df.index.duplicated(),]
    true_df.to_csv(os.path.join(args.out_dir, f"X_true_masked_transgcn_extend_{extend_target}.csv"))

    pred_df = pd.DataFrame(out_mat, index=ids, columns=gene_names_)
    pred_df = pred_df.loc[~pred_df.index.duplicated(),]
    pred_df.to_csv(os.path.join(args.out_dir, f"X_pred_masked_transgcn_extend_{extend_target}.csv"))  
    
    
    if args.output_variance:
        var_mat = var_mat[:, loss_mask]
        var_df = pd.DataFrame(var_mat, index=ids, columns=gene_names_)
        var_df = var_df.loc[~var_df.index.duplicated(),]
        var_df.to_csv(os.path.join(args.out_dir, f"X_pred_variance_masked_transgcn_extend_{extend_target}.csv"))
