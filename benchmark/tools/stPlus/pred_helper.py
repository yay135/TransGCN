import numpy as np


def get_pred(params):
    j, distances, indices, scRNA_data, genes_to_predict = params
    weights = 1 - (distances[j, :][distances[j, :] < 1]) / (
        np.sum(distances[j, :][distances[j, :] < 1])
    )
    weights = weights / (len(weights) - 1)
    
    return j, np.dot(
        weights, scRNA_data[genes_to_predict].iloc[indices[j, :][distances[j, :] < 1]]
    )
