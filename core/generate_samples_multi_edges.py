import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import anndata as ad
import numpy as np, gzip
import pandas as pd
import scanpy as sc
import torch
import random
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
from tqdm import tqdm
import requests
import argparse 
import json

from spatial_compat import drop_invalid_spatial_rows, ensure_sample_groups, ensure_spatial_format

try:
    ad.settings.allow_write_nullable_strings = True
except AttributeError:
    pass


def get_gene_name_from_ensembl(ensembl_id, local_cache={}):
    if ensembl_id in local_cache:
        return local_cache[ensembl_id]

    server = "https://rest.ensembl.org"
    ext = f"/lookup/id/{ensembl_id}?"
    headers = {"Content-Type": "application/json"}

    try:
        response = requests.get(server + ext, headers=headers)
        response.raise_for_status()  # Raise an exception for HTTP errors
        decoded_response = response.json()
        local_cache[ensembl_id] = decoded_response.get("display_name", "Gene name not found")
        return local_cache[ensembl_id]

    except requests.exceptions.RequestException as e:
        return f"Error fetching data: {e}"
    
def convert_ensembl_to_gene_names(ensembl_ids):

    def lower_all(strs):
        return [s.lower() for s in strs]

    if not os.path.exists("ensembl_to_gene_name_cache.json"):
        local_cache = {}
    else:
        local_cache = json.load(open("ensembl_to_gene_name_cache.json", "r"))
    
    def lower_all(strs):
        return [s.lower() for s in strs]
    
    gene_names = []
    for ensembl_id in tqdm(ensembl_ids, total=len(ensembl_ids)):
        # time.sleep(0.1)  # To respect API rate limits
        if ensembl_id.startswith("ENSG") or ensembl_id.startswith("ENSMUSG"):
            gene_name = get_gene_name_from_ensembl(ensembl_id, local_cache)
            gene_names.append(gene_name)
        else:
            gene_names.append(ensembl_id)
            
    json.dump(local_cache, open("ensembl_to_gene_name_cache.json", "w"))
    return lower_all(gene_names)

def convert_to_numpy_array_if_sparse(matrix):
    """
    Converts a scipy.sparse.csr_matrix to a numpy.ndarray if the input is a CSR matrix.
    Otherwise, it returns the input as is.

    Args:
        matrix: The input matrix, which can be a numpy.ndarray or a scipy.sparse.csr_matrix.

    Returns:
        A numpy.ndarray representation of the input matrix.
    """
    if isinstance(matrix, csr_matrix):
        return matrix.toarray()
    else:
        return matrix

def load_npy_gz(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        return np.load(f, allow_pickle=False)



parser = argparse.ArgumentParser(description="Generate samples")
parser.add_argument("--xenium_h5ad", type=str, required=True, help="Path to the Xenium h5ad file")
parser.add_argument("--scrna_h5ad", type=str, required=True, help="Path to the scRNA-seq h5ad file")
parser.add_argument("--seed", type=int, default=42, help="Random seed for subsampling.")
parser.add_argument("--mode", type=str, choices=["LSGO", "X2X"], default="X2X", help="Gene split mode.")
parser.add_argument("--masked_genes_ratio", type=float, default=0.16, help="Ratio of genes to mask.")
parser.add_argument("--output_dir", type=str, required=True, help="Output directory for samples and edge index.")
parser.add_argument("--max_cluster_size", type=int, default=128, help="Maximum cluster size for sampling.")
parser.add_argument("--predictor_file", type=str, required=True, help="Path to the predictor h5ad file.")
parser.add_argument("--predicted_file", type=str, required=True, help="Path to the predicted h5ad file.")
parser.add_argument("--edge_index_file", type=str, required=True, help="Path to save the edge index file.")
parser.add_argument("--pre_normalized_sc", action="store_true", help="Indicate if scRNA-seq data is pre-normalized.")
parser.add_argument("--n_sample_scale", default=3, type=int, help="scale of the number of samples to generate.")
parser.add_argument('--edge_cov_gene_list', type=str, nargs='+', default=[], help="list of gene names text file to generate edges.")
parser.add_argument('--sim_spot', action='store_true', help="whether to simulate spots by merging nearby cells.")
parser.add_argument("--key_sc", default=None, help="Optional scRNA obs column or comma-separated columns used to group training neighborhoods.")
parser.add_argument("--key_xe", default=None, help="Optional Xenium/spatial obs column or comma-separated columns used to group spatial rows.")

args = parser.parse_args()
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)
adata_xe = ad.read_h5ad(args.xenium_h5ad)
adata_xe, _ = drop_invalid_spatial_rows(adata_xe, label=args.xenium_h5ad)
ensure_sample_groups(adata_xe, label=args.xenium_h5ad, sample_key=args.key_xe)

cov_gene_list = list(args.edge_cov_gene_list)
cov_list = [cov_gene_list[i] for i in range(0, len(cov_gene_list), 2)]
gene_list = [cov_gene_list[i] for i in range(1, len(cov_gene_list), 2)]
assert(len(cov_list) == len(gene_list))

print(cov_list)
print(gene_list)

masked_genes_ratio = args.masked_genes_ratio

adata_xe.var_names = adata_xe.var_names.str.lower()
adata_xe.var_names_make_unique()

adata_scrna = ad.read_h5ad(args.scrna_h5ad)
adata_scrna, _ = drop_invalid_spatial_rows(adata_scrna, label=args.scrna_h5ad)
ensure_sample_groups(adata_scrna, label=args.scrna_h5ad, sample_key=args.key_sc)
if args.sim_spot:
    # --- keep original cell-level adata around (DON'T overwrite before using obs) ---
    adata_cells = adata_scrna.copy()

    # parameters (pick sensible defaults if not in args)
    k_min = 3
    k_max = 15
    n_spots = adata_cells.n_obs  # how many pseudo-spots to generate
    neighbor_k = 20  # sample members from local neighbors

    # Ensure coords exist
    if ("x_coord" not in adata_cells.obs.columns) or ("y_coord" not in adata_cells.obs.columns):
        raise ValueError("adata_scrna.obs must contain 'x_coord' and 'y_coord' for spot simulation.")

    coords = adata_cells.obs[["x_coord", "y_coord"]].to_numpy()

    X = adata_cells.X
    is_sparse = hasattr(X, "tocsr")

    spot_X = []
    spot_x = []
    spot_y = []
    spot_sample = []
    spot_members = []  # optional, can remove if you don't need bookkeeping

    rng = np.random.default_rng(getattr(args, "seed", None))

    for sample_id in adata_cells.obs["sample"].unique():
        group_indices = np.flatnonzero(np.asarray(adata_cells.obs["sample"] == sample_id))
        group_coords = coords[group_indices]
        group_n_spots = len(group_indices)
        nn = NearestNeighbors(n_neighbors=min(neighbor_k, group_coords.shape[0]), algorithm="auto")
        nn.fit(group_coords)
        neigh_idx = nn.kneighbors(return_distance=False)

        for _ in tqdm(range(group_n_spots), desc=f"Simulating spots for {sample_id}"):
            anchor_local = rng.integers(0, group_n_spots)
            k = int(rng.integers(k_min, k_max + 1))

            candidates = group_indices[neigh_idx[anchor_local]]
            replace = k > candidates.shape[0]
            members = rng.choice(candidates, size=k, replace=replace)

            if is_sparse:
                v = X[members].mean(axis=0)
                v = np.asarray(v).ravel()
            else:
                v = X[members].mean(axis=0)

            spot_X.append(v)

            mx = float(coords[members, 0].mean())
            my = float(coords[members, 1].mean())
            spot_x.append(mx)
            spot_y.append(my)
            spot_sample.append(sample_id)
            spot_members.append(members)

    spot_X = np.vstack(spot_X)

    # Build AnnData of pseudo-spots
    adata_scrna = ad.AnnData(X=spot_X)
    adata_scrna.var_names = adata_cells.var_names.copy()
    adata_scrna.obs_names = np.array([f"spot_{i}" for i in range(n_spots)], dtype=str)
    adata_scrna.obs["x_coord"] = np.array(spot_x)
    adata_scrna.obs["y_coord"] = np.array(spot_y)
    adata_scrna.obs["sample"] = np.array(spot_sample, dtype=str)

    # Optional: store spot size if you want it later
    adata_scrna.obs["spot_size"] = [len(m) for m in spot_members]

adata_scrna.var_names = adata_scrna.var_names.str.lower()
adata_scrna.var_names_make_unique()
common_genes = adata_xe.var_names.intersection(adata_scrna.var_names)

if not args.pre_normalized_sc:
    sc.pp.normalize_total(adata_scrna)
    sc.pp.log1p(adata_scrna)

# predictor genes
genes_to_keep = common_genes.tolist()
# predicted genes
genes_to_predict = [gene for gene in adata_scrna.var_names if gene not in genes_to_keep]

adata_scrna_large = adata_scrna[:, genes_to_predict].copy()

if args.mode == "LSGO":
    # transfer part of predictor to predicted for masked-gene benchmarking
    transfer = random.sample(genes_to_keep, k=int(masked_genes_ratio * len(genes_to_keep)))
    predictor = [g for g in genes_to_keep if not g in transfer]
    adata_scrna_small = adata_scrna[:, predictor].copy()
    adata_scrna_large = ad.concat([adata_scrna_large, adata_scrna[:, transfer].copy()], axis=1)
else:
    # X2X: use all genes measurable in Xenium as input, impute only scRNA genes absent from Xenium
    transfer = []
    predictor = genes_to_keep
    adata_scrna_small = adata_scrna[:, predictor].copy()

if adata_scrna_small.n_vars == 0:
    raise ValueError("No predictor genes found between Xenium and scRNA h5ad.")
if adata_scrna_large.n_vars == 0:
    raise ValueError("No genes left to predict after matching Xenium genes to scRNA h5ad.")
print(
    f"{args.mode} gene split: predictor={adata_scrna_small.n_vars}, "
    f"predicted={adata_scrna_large.n_vars}, matched={len(genes_to_keep)}, masked_overlap={len(transfer)}",
    flush=True,
)

# Filter out duplicated genes (keep the first occurrence)
adata_scrna_large = adata_scrna_large[:, ~adata_scrna_large.var_names.duplicated()].copy()
adata_scrna_small = adata_scrna_small[:, ~adata_scrna_small.var_names.duplicated()].copy()


edge_index = []

# get a union for different gene list
cov_genes_union = []
for _list in gene_list:
    with open(_list, "r") as f:
        genes = [line.strip() for line in f]
        genes = convert_ensembl_to_gene_names(genes)
        cov_genes_union.extend(genes)
        
cov_genes_union = sorted(set(cov_genes_union))
        

# common_genes_small = adata_scrna_small.var_names.intersection(cov_genes_union)
# adata_scrna_small = adata_scrna_small[:, common_genes_small].copy()

# common_genes_large = adata_scrna_large.var_names.intersection(cov_genes_union)
# adata_scrna_large = adata_scrna_large[:, common_genes_large].copy()


adata_scrna_small.write_h5ad(args.predictor_file)
adata_scrna_large.write_h5ad(args.predicted_file)
        

for cov_file, _list in zip(cov_list, gene_list):

    cov_matrix = load_npy_gz(cov_file)
    with open(_list, "r") as f:
        genes = [line.strip() for line in f]
    genes = convert_ensembl_to_gene_names(genes)
    
    assert cov_matrix.shape[0] == len(genes)

    genes = np.array(genes)
    
    def np_where_wrap(arr, val):
        res = np.where(arr == val)[0]
        if len(res) == 0:
            return -1
        else:
            return res[0]
        
    def special_fill(mat, idx):
        sub = np.zeros((len(idx), len(idx)), dtype=mat.dtype)
        for i, ii in enumerate(idx):
            for j, jj in enumerate(idx):
                if 0 <= ii < mat.shape[0] and 0 <= jj < mat.shape[1]:
                    sub[i, j] = mat[ii, jj]   # valid index: take value from mat
                else:
                    sub[i, j] = 0.0
                    
        return sub
        
    gene_idx = [np_where_wrap(genes, gene) for gene in adata_scrna_small.var_names.append(adata_scrna_large.var_names)]

    subset_cov_matrix = special_fill(cov_matrix, gene_idx)
    subset_cov_matrix = np.abs(subset_cov_matrix)
    
    valid_matrix = np.abs(subset_cov_matrix[np.triu_indices_from(subset_cov_matrix, k=1)])
    valid_matrix = valid_matrix[valid_matrix != 0]

    threshold = np.quantile(valid_matrix, 0.95)  
    threshold = max(0.4, threshold)
    
    print(f"{gene_list} threshold: {threshold}")

    n_genes = adata_scrna_small.X.shape[1] + adata_scrna_large.X.shape[1]

    edge_index_ = []
    for i in range(n_genes):
        for j in range(i+1, n_genes):
            if abs(subset_cov_matrix[i, j]) >= threshold:
                edge_index_.append([i, j])
                edge_index_.append([j, i])  # for undirected
        
    edge_index.extend(edge_index_)
                            
edge_index = [list(x) for x in sorted(set(tuple(pair) for pair in edge_index))]

edge_index = torch.tensor(edge_index).t().contiguous()
torch.save(edge_index, args.edge_index_file)

print(edge_index.shape)

max_cluster_size = args.max_cluster_size

folder = args.output_dir
if not os.path.exists(folder):
    os.makedirs(folder)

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

sample_number = 0
for sample_id in adata_scrna_small.obs['sample'].unique():
  print(sample_id)
  sample_size = sum(adata_scrna_small.obs['sample'] == sample_id)
  max_cluster_size_sample = min(max_cluster_size, sample_size)
  adata_scrna_small_sample = adata_scrna_small[adata_scrna_small.obs['sample'] == sample_id].copy()
  adata_scrna_large_sample = adata_scrna_large[adata_scrna_small.obs['sample'] == sample_id].copy()

  coords = np.array([adata_scrna_small_sample.obs['x_coord'], adata_scrna_small_sample.obs['y_coord']]).T
  nbrs = NearestNeighbors(n_neighbors=max_cluster_size_sample, algorithm='auto').fit(coords)

  adata_scrna_large_sample.X = standard_scale(convert_to_numpy_array_if_sparse(adata_scrna_large_sample.X), return_scaled_only=True)
  adata_scrna_small_sample.X = standard_scale(convert_to_numpy_array_if_sparse(adata_scrna_small_sample.X), return_scaled_only=True)
  
  pbar = tqdm(range(args.n_sample_scale * sample_size // max_cluster_size_sample))
  for _ in pbar:
      x, y = coords[np.random.randint(0, len(coords))]
      distances, indices = nbrs.kneighbors([[x, y]], n_neighbors=max_cluster_size_sample)
      sample = adata_scrna_large_sample.X[indices[0]]
      sample_small = adata_scrna_small_sample.X[indices[0]]
      
      # make sure all samples are the same size
      if len(sample) != max_cluster_size:
          sample = np.pad(sample, ((0, max_cluster_size - len(sample)), (0, 0)), 'constant', constant_values=0)
      
      # make sure all samples are the same size
      if len(sample_small) != max_cluster_size:
          sample_small = np.pad(sample_small, ((0, max_cluster_size - len(sample_small)), (0, 0)), 'constant', constant_values=0)

      samples = np.concatenate((sample_small, sample), axis=1)

      pbar.set_description(f"cluster center: ({x:.2f}, {y:.2f}), size: {samples.shape}")

      np.save(os.path.join(folder, f"kmeans_cluster_{sample_number:08d}.npy"), samples)
      sample_number += 1
