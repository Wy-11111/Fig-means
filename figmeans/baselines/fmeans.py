"""f-means (Jin et al.), simplified re-implementation without the memory-efficient accelerator.

Stage 1 (initialisation): k-means++ centres, then a few greedy passes that assign each
  point to the cluster minimising  eta*||x-c_j||^2 + (1-eta)*increase of |S_j| d_j^2  (fairness loss).
Stage 2 (grouping): Lloyd iterations; then equal-distance grouping of squared distances
  into n_groups groups, group rank i (1 = farthest), weight w = (1/i)^theta.
Stage 3 (ranking/refinement): Lloyd iterations whose refinement uses the weighted mean.
"""
import numpy as np

from ..metrics import sq_dists
from .common import init_kmeanspp, means, nearest


def _init(X, k, seed, eta, passes):
    labels, centers = init_kmeanspp(X, k, seed)
    for _ in range(passes):
        D = sq_dists(X, centers)
        size = np.bincount(labels, minlength=k).astype(np.float64)
        dj = np.zeros(k)
        for j in range(k):
            m = labels == j
            if m.any():
                dj[j] = D[m, j].max()
        # fairness-loss increase if x joins cluster j: (|S_j|+1)*max(d_j, D_xj) - |S_j| d_j
        fair_inc = (size[None, :] + 1.0) * np.maximum(dj[None, :], D) - size[None, :] * dj[None, :]
        labels = (eta * D + (1.0 - eta) * fair_inc).argmin(1).astype(np.int64)
        centers = means(X, labels, k, old=centers)
    return labels, centers


def fit(X, groups, k, *, seed=0, eta=0.7, theta=1.0, n_groups=10, init_passes=5, max_iter=20,
        callback=None, **_):
    X = np.ascontiguousarray(X, dtype=np.float64)
    labels, centers = _init(X, k, seed, eta, init_passes)
    half = max(1, max_iter // 2)
    it = 0
    for _ in range(half):                         # grouping stage: plain Lloyd
        it += 1
        labels = nearest(X, centers)
        centers = means(X, labels, k, old=centers)
        if callback is not None:
            callback(it, labels, centers)
    D = sq_dists(X, centers)[np.arange(len(X)), labels]
    rank = np.clip(np.floor(n_groups * (1.0 - D / max(D.max(), 1e-12))).astype(int) + 1, 1, n_groups)
    w = (1.0 / rank) ** theta
    for _ in range(max_iter - half):              # ranking stage: weighted refinement
        it += 1
        new = nearest(X, centers)
        sums = np.zeros_like(centers)
        np.add.at(sums, new, w[:, None] * X)
        ws = np.bincount(new, weights=w, minlength=k)
        nz = ws > 0
        centers[nz] = sums[nz] / ws[nz, None]
        if callback is not None:
            callback(it, new, centers)
        if np.array_equal(new, labels):
            labels = new
            break
        labels = new
    return {"labels": nearest(X, centers), "centers": centers, "iterations": it}
