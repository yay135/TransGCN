import scanpy as sc
import pandas as pd
from scipy import io
import pandas as pd
import anndata as ad
import tangram as tg
import numpy as np
import scipy.sparse as sp
import os

adata_visium = sc.read_visium(
    path="Human_Colorectal_Cancer_11_mm_Capture_Area_(FFPE)",
    count_file="filtered_feature_bc_matrix.h5"
)

sc.pp.normalize_total(adata_visium)
sc.pp.log1p(adata_visium)

adata_sc = ad.AnnData(X=adata_visium.X)
adata_sc.obs_names = adata_visium.obs_names
adata_sc.var_names = adata_visium.var_names


cell_coords = adata_visium.obsm['spatial']

adata_sc.obs['spatial_x'] = cell_coords[:, 0].astype(np.float32)
adata_sc.obs['spatial_y'] = cell_coords[:, 1].astype(np.float32)

adata_sc.var_names_make_unique()

adata_sc.write_h5ad("visium_conformed.h5ad")