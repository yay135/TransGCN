#!/usr/bin/env python
"""
# Authors: Shengquan Chen, Boheng Zhang, Xiaoyang Chen
# Created Time : Sat 28 Nov 2020 08:31:29 PM CST
# File Name: utils.py
# Description:

"""
import pickle
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import scipy.stats as st
from tqdm import tqdm

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

def pred_genes(
    net, val_loader, train_lab, scRNA_data, genes_to_predict, n_neighbors=10
):
    net.eval()
    """
    net: trained model
    val_loader: DataLoader of train_set without shuffle
    train_lab: labels of train_set, 1 for spatial data while 0 for scRNA-seq data
    scRNA_data: measured scRNA-seq data
    genes_to_predict: genes to predict (1D numpy array)
    """
    scRNA_data = scRNA_data.loc[:, ~scRNA_data.columns.duplicated()]

    net.eval()
    fm_mus = []
    for batch_idx, (x, _) in tqdm(enumerate(val_loader), total=len(val_loader)):
        x = x.to(next(net.parameters()).device)
        decode_output, mu = net(x)
        fm_mus.append(mu.cpu().detach().numpy())

    fm_mu = np.concatenate(fm_mus, axis=0)

    scRNA_transformed = fm_mu[train_lab != 1, :]
    spatial_transformed = fm_mu[train_lab == 1, :]
    nbrs = NearestNeighbors(
        n_neighbors=n_neighbors, algorithm="auto", metric="cosine"
    ).fit(scRNA_transformed)
    pred_res = pd.DataFrame(
        np.zeros((spatial_transformed.shape[0], genes_to_predict.shape[0])),
        columns=genes_to_predict,
    )
    distances, indices = nbrs.kneighbors(spatial_transformed)

    # for j in tqdm(range(0,spatial_transformed.shape[0])):
    #     weights = 1-(distances[j,:][distances[j,:]<1])/(np.sum(distances[j,:][distances[j,:]<1]))
    #     weights = weights/(len(weights)-1)
    #     pred_res.iloc[j,:] = np.dot(weights,scRNA_data[genes_to_predict].iloc[indices[j,:][distances[j,:] < 1]])
    
    X = scRNA_data[genes_to_predict].to_numpy()          # shape: (n_cells, n_genes)
    idx = indices                                       # shape: (n_spatial, k)
    dist = distances                                    # shape: (n_spatial, k)

    def compute_row(j, eps=1e-12):
        d = dist[j]
        ii = idx[j]

        m = d < 1
        if not np.any(m):
            # No neighbors under threshold -> choose a fallback (zeros or NaN or nearest)
            return np.zeros(X.shape[1], dtype=np.float64)

        d_sel = d[m]
        i_sel = ii[m]

        s = d_sel.sum()
        if s <= eps:
            # all distances ~0 -> uniform weights
            w = np.full(len(d_sel), 1.0 / len(d_sel), dtype=np.float64)
        else:
            w = 1.0 - (d_sel / (s + eps))

            # match your normalization: weights/(len(weights)-1)
            # guard against len=1
            denom = max(len(w) - 1, 1)
            w = w / denom

        return w @ X[i_sel]   # returns (n_genes,)

    # run in parallel
    n_jobs = -1  # use all cores; or set explicitly
    pred = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(compute_row)(j) for j in tqdm(range(dist.shape[0]))
    )

    pred = np.vstack(pred)  # (n_spatial, n_genes)

    # write back to your DataFrame once
    pred_res.loc[:, genes_to_predict] = pred

    return pred_res


def select_top_variable_genes(data_mtx, top_k):
    """
    data_mtx: data matrix (cell by gene)
    top_k: number of highly variable genes to choose
    """
    var = np.var(data_mtx, axis=0)
    ind = np.argpartition(var, -top_k)[-top_k:]
    return ind


def save_obj(obj, name):
    with open(name + ".pkl", "wb") as f:
        pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)


def load_obj(name):
    with open(name + ".pkl", "rb") as f:
        obj = pickle.load(f)
    return obj


def calc_corr(spatial_df, pred_res, test_gene):
    """
    spatial_df: original spatial data (cell by gene dataframe)
    pred_res: predicted results (cell by gene dataframe)
    test_gene: genes to calculate Spearman correlation
    """
    correlation = []
    for gene in test_gene:
        correlation.append(st.spearmanr(spatial_df[gene], pred_res[gene])[0])
    return correlation
