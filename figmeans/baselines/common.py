import numpy as np
from sklearn.cluster import kmeans_plusplus

from ..metrics import sq_dists


class ResourceLimit(Exception):
    """Raised when a method would need more memory than the configured limit (reported as OOM)."""


def init_kmeanspp(X, k, seed):
    centers, _ = kmeans_plusplus(X, k, random_state=seed)
    centers = centers.astype(np.float64)
    labels = sq_dists(X, centers).argmin(1).astype(np.int64)
    return labels, centers


def means(X, labels, k, old=None):
    d = X.shape[1]
    sums = np.zeros((k, d))
    np.add.at(sums, labels, X)
    cnt = np.bincount(labels, minlength=k).astype(np.float64)
    centers = np.zeros((k, d)) if old is None else old.copy()
    nz = cnt > 0
    centers[nz] = sums[nz] / cnt[nz, None]
    return centers


def nearest(X, centers):
    return sq_dists(X, centers).argmin(1).astype(np.int64)
