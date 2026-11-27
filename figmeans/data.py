"""Datasets, subsampling, the horizontal (row-wise) partition, and the bounds on the group proportions.

Prepared datasets live in data/processed/<NAME>.npz with the arrays
  X (n, d) float64, standardized;  g (n,) integer ids of the protected groups;  group_names.
Run scripts/download_data.py and then scripts/prepare_data.py once to create them.
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")


def standardize(X):
    X = np.asarray(X, dtype=np.float64)
    keep = X.std(0) > 0
    X = X[:, keep]
    return (X - X.mean(0)) / X.std(0)


def load(name):
    """Load a prepared dataset, or a synthetic one when name starts with 'Synthetic'."""
    if name.startswith("Synthetic"):
        n = int(name.split("-")[1]) if "-" in name else 5000
        return synthetic(n)
    path = os.path.join(PROCESSED, f"{name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run scripts/download_data.py and scripts/prepare_data.py.")
    z = np.load(path, allow_pickle=True)
    return z["X"], z["g"].astype(np.int64)


def synthetic(n=5000, d=4, k_true=6, n_groups=2, outlier_frac=0.01, seed=0):
    """Gaussian blobs whose group proportions differ by blob, plus a few outliers.

    Used for the tests and for the QUICK=1 smoke test; not a dataset of the paper.
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 4.0, (k_true, d))
    blob = rng.integers(0, k_true, n)
    X = centers[blob] + rng.normal(0, 1.0, (n, d))
    share = np.linspace(0.15, 0.85, k_true)            # group-1 share per blob
    g = (rng.random(n) < share[blob]).astype(np.int64)
    if n_groups > 2:
        g = np.where(rng.random(n) < 0.3, rng.integers(0, n_groups, n), g)
    n_out = int(outlier_frac * n)
    if n_out:
        X[:n_out] += rng.normal(0, 12.0, (n_out, d))
    return standardize(X), g


def subsample(X, g, size, seed):
    if size is None or size >= len(X):
        return X, g
    idx = np.random.default_rng(seed).choice(len(X), size, replace=False)
    return X[idx], g[idx]


def dirichlet_partition(g, n_clients, alpha, seed):
    """Row-wise split: for every protected group, its rows are spread over clients with
    proportions drawn from Dir(alpha * 1_M). Small alpha -> clients differ strongly."""
    rng = np.random.default_rng(seed)
    clients = np.empty(len(g), dtype=np.int64)
    for gid in np.unique(g):
        idx = np.flatnonzero(g == gid)
        rng.shuffle(idx)
        p = rng.dirichlet(alpha * np.ones(n_clients))
        cuts = (np.cumsum(p)[:-1] * len(idx)).astype(int)
        for m, part in enumerate(np.split(idx, cuts)):
            clients[part] = m
    # make sure no client is empty
    for m in range(n_clients):
        if not np.any(clients == m):
            clients[rng.integers(len(g))] = m
    return clients


def group_bounds(g, mode="abs", eps=0.05, delta=0.2):
    """Bounds [alpha_g, beta_g] on the proportion of every group in a cluster (rho_g = proportion in the data).

    mode='abs': [max(0, rho-eps), min(1, rho+eps)]      (two groups)
    mode='rel': [rho*(1-delta), min(1, rho/(1-delta))]  (more than two groups, as in Bera et al.)
    Returns (alpha, beta, rho).
    """
    rho = np.bincount(g) / len(g)
    if mode == "abs":
        return np.maximum(0.0, rho - eps), np.minimum(1.0, rho + eps), rho
    return rho * (1 - delta), np.minimum(1.0, rho / (1 - delta)), rho
