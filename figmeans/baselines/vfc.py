"""VFC: Variational Fair Clustering (Ziko, Yuan, Granger, Ben Ayed, AAAI 2021), k-means version.

Re-implemented from the paper for the unified harness (the official code is at
github.com/imtiazziko/Variational-Fair-Clustering).

Energy  E(S) = sum_p s_p^T a_p  +  lam * sum_k KL(U || P_k)  (+ entropy barrier sum_p s_p^T log s_p)
  a_pk = ||x_p - c_k||^2,   U = population group shares mu_j,   P_k(j) = b_j^T s_k / 1^T s_k
Bound optimisation (concave-convex): with S^i fixed, every point's update is independent:
  s_p <- normalise(s_p^i * softmax((-a_p - lam * b_p^i) / L))   (official update, L = 2),   b_pk^i = sum_j mu_j / (1^T s_k^i) - mu_j [g_p = j] / (b_j^T s_k^i)
the centres are the means of the hard labels argmax_k s_pk (official code: kmeans_update on l).

Numerical note: the soft group counts get a pseudo-count of 1, otherwise mu_j / (b_j^T s_k) explodes
when a cluster holds almost no soft mass of a group.
Scale: the fairness gradient is O(K / N) per point while a_pk is O(1) on z-scored data, so we use
lam = lam_v * N / K, which makes lam_v comparable across dataset sizes (tuned on validation subsets).
"""
import numpy as np

from ..metrics import sq_dists
from .common import init_kmeanspp


def _softmax_neg(Z):
    Z = -Z
    Z -= Z.max(1, keepdims=True)
    np.exp(Z, out=Z)
    Z /= Z.sum(1, keepdims=True)
    return Z


def fit(X, groups, k, *, seed=0, lam_v=1.0, L=2.0, max_iter=20, bound_iter=20, tol=1e-4, callback=None, **_):
    X = np.ascontiguousarray(X, dtype=np.float64)
    groups = np.asarray(groups, dtype=np.int64)
    N = len(X)
    R = int(groups.max()) + 1
    mu = np.bincount(groups, minlength=R) / N
    Bmat = np.zeros((N, R))
    Bmat[np.arange(N), groups] = 1.0
    lam = lam_v * N / k
    labels, centers = init_kmeanspp(X, k, seed)
    S = np.zeros((N, k))
    S[np.arange(N), labels] = 1.0
    it = 0
    for it in range(1, max_iter + 1):
        A = sq_dists(X, centers)
        S = _softmax_neg(A.copy())                             # bound_update starts from softmax(-a_p)
        for _ in range(bound_iter):
            nk = S.sum(0) + 1.0                                # pseudo-count 1 (see the module note)
            mjk = Bmat.T @ S + 1.0
            grad = (mu[:, None] / nk[None, :]).sum(0)[None, :] - (mu[groups][:, None] / mjk[groups])
            # official update (src/bound_update.py): S <- normalise(S * softmax((-a_p - lam b) / L)),
            # computed in the log domain (= softmax(log S - (a_p + lam b) / L)) to avoid 0/0
            with np.errstate(divide="ignore"):
                S_new = _softmax_neg((A + lam * grad) / L - np.log(S))
            # guard against trivial solutions, as in the official code: keep S if a cluster would vanish
            if len(np.unique(S_new.argmax(1))) < k:
                break
            change = np.abs(S_new - S).max()
            S = S_new
            if change < tol:
                break
        # as in the official code, the centres are the means of the hard labels argmax_k s_pk
        labels = S.argmax(1).astype(np.int64)
        old = centers.copy()
        for j in range(k):
            m = labels == j
            if m.any():
                centers[j] = X[m].mean(0)
        if callback is not None:
            callback(it, labels, centers)
        if np.abs(centers - old).max() < 1e-7:
            break
    # report the hard clustering with its own means (as for every other method)
    for j in range(k):
        m = labels == j
        if m.any():
            centers[j] = X[m].mean(0)
    return {"labels": labels, "centers": centers, "iterations": it}
