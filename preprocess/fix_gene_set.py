import anndata as ad
import scanpy as sc

adata_sc = ad.read_h5ad("combined_union.trim_50000_2000.h5ad")
adata_sc.var_names_make_unique()

adata_sc.var_names = adata_sc.var_names.str.lower()

n_select = 800

sc.pp.highly_variable_genes(
    adata_sc, flavor="seurat", n_top_genes=n_select)

adata_sc = adata_sc[:, adata_sc.var.highly_variable]

adata_sc.write_h5ad("combined_union.trim_50000_2000.hvg800.h5ad")


