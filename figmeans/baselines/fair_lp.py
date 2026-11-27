"""Fair-LP (Bera, Chakrabarty, Flores, Negahbani, NeurIPS 2019), simplified.

1) vanilla k-means (k-means++ + Lloyd) gives centres;
2) fair assignment LP with fixed centres:  min sum_ij x_ij ||p_i - c_j||^2
   s.t. sum_j x_ij = 1,  alpha_g * |C_j| <= |C_j cap G_g| <= beta_g * |C_j|,  x >= 0;
3) rounding by argmax (the paper uses an iterative rounding with small additive violation).
Centres are then recomputed as means of the fair assignment.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from sklearn.cluster import KMeans

from ..data import group_bounds
from ..metrics import sq_dists
from .common import ResourceLimit, means


def fit(X, groups, k, *, seed=0, bound="abs", eps=0.05, delta=0.2, time_limit=3600.0,
        max_vars=5_000_000, **_):
    n = len(X)
    if n * k > max_vars:
        raise ResourceLimit(f"LP with {n * k} variables exceeds max_vars")
    km = KMeans(k, n_init=1, random_state=seed, max_iter=50).fit(X)
    centers = km.cluster_centers_
    D = sq_dists(X, centers)
    alpha, beta, _ = group_bounds(groups, bound, eps, delta)
    R = len(alpha)
    # equality: one row per point
    rows = np.repeat(np.arange(n), k)
    cols = np.arange(n * k)
    A_eq = sp.csr_matrix((np.ones(n * k), (rows, cols)), shape=(n, n * k))
    b_eq = np.ones(n)
    # inequality: for each cluster j, group g: upper and lower share constraints
    data, r_idx, c_idx = [], [], []
    row = 0
    pts = np.arange(n)
    for j in range(k):
        col_j = pts * k + j
        for gg in range(R):
            ind = (groups == gg).astype(np.float64)
            data.append(ind - beta[gg]); r_idx.append(np.full(n, row)); c_idx.append(col_j); row += 1
            data.append(alpha[gg] - ind); r_idx.append(np.full(n, row)); c_idx.append(col_j); row += 1
    A_ub = sp.csr_matrix((np.concatenate(data), (np.concatenate(r_idx), np.concatenate(c_idx))),
                         shape=(row, n * k))
    res = linprog(D.ravel(), A_ub=A_ub, b_ub=np.zeros(row), A_eq=A_eq, b_eq=b_eq,
                  bounds=(0, None), method="highs", options={"time_limit": time_limit})
    if res.status == 1:
        raise TimeoutError("Fair-LP time limit")
    if res.x is None:
        raise RuntimeError(f"Fair-LP failed: {res.message}")
    labels = res.x.reshape(n, k).argmax(1).astype(np.int64)
    centers = means(X, labels, k, old=centers)
    return {"labels": labels, "centers": centers, "iterations": 1}
