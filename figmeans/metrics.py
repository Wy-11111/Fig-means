"""Evaluation metrics.

sse        sum of squared distances to the assigned centroid (SSE).
prop_gap   max_{k,g} |p_gk - rho_g|: largest gap between the proportion of a group in a cluster and in the whole
           dataset (largest proportion gap; group fairness, lower is better).
max_d      mean over the clusters of the largest distance from the centroid to a data point of the cluster.
           The maximum-to-average distance ratio of the paper is max_d / sqrt(sse / n) (individual fairness,
           lower is better); the experiment and plotting scripts compute it from the two columns.
variance   sum over the clusters of the variance of the distances to the centroid (stored in the result files,
           not reported in the paper).
"""
import math

import numpy as np
from sklearn.neighbors import NearestNeighbors


def sq_dists(X, C):
    """Squared Euclidean distances, shape (n, k)."""
    xx = np.einsum("ij,ij->i", X, X)[:, None]
    cc = np.einsum("ij,ij->i", C, C)[None, :]
    return np.maximum(xx + cc - 2.0 * X @ C.T, 0.0)


def sse(X, labels, centers):
    diff = X - centers[labels]
    return float(np.einsum("ij,ij->", diff, diff))


def prop_gap(labels, groups, k, n_groups=None):
    n_groups = int(groups.max()) + 1 if n_groups is None else n_groups
    rho = np.bincount(groups, minlength=n_groups) / len(groups)
    counts = np.zeros((k, n_groups))
    np.add.at(counts, (labels, groups), 1.0)
    sizes = counts.sum(1)
    ok = sizes > 0
    p = counts[ok] / sizes[ok, None]
    return float(np.abs(p - rho[None, :]).max())


def max_d(X, labels, centers):
    d = np.sqrt(np.einsum("ij,ij->i", X - centers[labels], X - centers[labels]))
    out = []
    for j in np.unique(labels):
        out.append(d[labels == j].max())
    return float(np.mean(out))


def neighborhood_radius(X, k):
    """r(x): distance to the ceil(n/k)-th nearest neighbour (the point itself counts)."""
    m = max(1, math.ceil(len(X) / k))
    nn = NearestNeighbors(n_neighbors=m).fit(X)
    dist, _ = nn.kneighbors(X)
    return np.maximum(dist[:, -1], 1e-12)


def variance(X, labels, centers):
    d = np.sqrt(np.einsum("ij,ij->i", X - centers[labels], X - centers[labels]))
    tot = 0.0
    for j in np.unique(labels):
        dj = d[labels == j]
        tot += float(((dj - dj.mean()) ** 2).mean())
    return tot


def all_metrics(X, labels, centers, groups, k):
    return {
        "sse": sse(X, labels, centers),
        "prop_gap": prop_gap(labels, groups, k),
        "max_d": max_d(X, labels, centers),
        "variance": variance(X, labels, centers),
        "n_clusters_used": int(len(np.unique(labels))),
    }
