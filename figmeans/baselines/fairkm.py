"""FairKM (Abraham, Deepak P, Sundaram, EDBT 2020): k-means with an attribute-balance term.

Re-implemented from the paper for the unified harness.

Objective  O = sum_k sum_{x in C_k} ||x - c_k||^2
             + lam * sum_k (|C_k| / N)^2 * sum_g (|C_k cap G_g| / |C_k| - rho_g)^2
           = SSE + lam / N^2 * sum_k sum_g (n_gk - rho_g n_k)^2
Optimisation (as in the paper): round-robin over the points; each point moves to the cluster that
minimises the exact change of O with the prototypes fixed and the counts kept live; the prototypes
are recomputed after every pass.

Scale: SSE is O(N) while the balance term is O(1), so we use lam = lam_f * N (lam_f tuned on validation
subsets).
"""
import numpy as np
from numba import njit

from ..metrics import sq_dists
from .common import init_kmeanspp, means


@njit(cache=True)
def _sweep(order, labels, groups, D, nk, ngk, rho, coef):
    K = D.shape[1]
    R = rho.shape[0]
    moves = 0
    for t in range(order.shape[0]):
        i = order[t]
        a = labels[i]
        if nk[a] <= 1.0:
            continue
        h = groups[i]
        # change of sum_g (n_ga - rho_g n_a)^2 when i leaves a
        da = 0.0
        for gg in range(R):
            old = ngk[a, gg] - rho[gg] * nk[a]
            new = old - ((1.0 if gg == h else 0.0) - rho[gg])
            da += new * new - old * old
        best = 0.0
        bb = -1
        for b in range(K):
            if b == a:
                continue
            db = 0.0
            for gg in range(R):
                old = ngk[b, gg] - rho[gg] * nk[b]
                new = old + ((1.0 if gg == h else 0.0) - rho[gg])
                db += new * new - old * old
            dj = D[i, b] - D[i, a] + coef * (da + db)
            if dj < best - 1e-12:
                best = dj
                bb = b
        if bb >= 0:
            labels[i] = bb
            nk[a] -= 1.0
            nk[bb] += 1.0
            ngk[a, h] -= 1.0
            ngk[bb, h] += 1.0
            moves += 1
    return moves


def fit(X, groups, k, *, seed=0, lam_f=1.0, max_iter=20, callback=None, **_):
    X = np.ascontiguousarray(X, dtype=np.float64)
    groups = np.asarray(groups, dtype=np.int64)
    N = len(X)
    R = int(groups.max()) + 1
    rho = np.bincount(groups, minlength=R) / N
    rng = np.random.default_rng(seed)
    labels, centers = init_kmeanspp(X, k, seed)
    nk = np.bincount(labels, minlength=k).astype(np.float64)
    ngk = np.zeros((k, R))
    np.add.at(ngk, (labels, groups), 1.0)
    coef = lam_f * N / (N * N)                     # lam / N^2 with lam = lam_f * N
    it = 0
    for it in range(1, max_iter + 1):
        D = sq_dists(X, centers)
        moves = _sweep(rng.permutation(N), labels, groups, D, nk, ngk, rho, coef)
        old = centers
        centers = means(X, labels, k, old=centers)
        if callback is not None:
            callback(it, labels, centers)
        if moves == 0 and np.abs(centers - old).max() < 1e-7:
            break
    return {"labels": labels, "centers": centers, "iterations": it}
