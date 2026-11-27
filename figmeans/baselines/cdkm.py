"""CDKM: Coordinate Descent Method for k-means (Nie et al., TPAMI).

Centres are implicit means maintained through per-cluster sums and counts; a point moves from
cluster a to b when the exact SSE change  n_b/(n_b+1)||x-m_b||^2 - n_a/(n_a-1)||x-m_a||^2  < 0.
"""
import numpy as np
from numba import njit

from .common import init_kmeanspp


@njit(cache=True)
def _sweep(order, X, labels, sums, nk):
    K, d = sums.shape
    moves = 0
    for t in range(order.shape[0]):
        i = order[t]
        a = labels[i]
        if nk[a] <= 1.0:
            continue
        da = 0.0
        for j in range(d):
            diff = X[i, j] - sums[a, j] / nk[a]
            da += diff * diff
        da *= nk[a] / (nk[a] - 1.0)
        best = 0.0
        bb = -1
        for b in range(K):
            if b == a:
                continue
            db = 0.0
            if nk[b] > 0:
                for j in range(d):
                    diff = X[i, j] - sums[b, j] / nk[b]
                    db += diff * diff
                db *= nk[b] / (nk[b] + 1.0)
            if db - da < best - 1e-12:
                best = db - da
                bb = b
        if bb >= 0:
            for j in range(d):
                sums[a, j] -= X[i, j]
                sums[bb, j] += X[i, j]
            nk[a] -= 1.0
            nk[bb] += 1.0
            labels[i] = bb
            moves += 1
    return moves


def fit(X, groups, k, *, seed=0, max_iter=20, callback=None, **_):
    X = np.ascontiguousarray(X, dtype=np.float64)
    labels, _ = init_kmeanspp(X, k, seed)
    sums = np.zeros((k, X.shape[1]))
    np.add.at(sums, labels, X)
    nk = np.bincount(labels, minlength=k).astype(np.float64)
    rng = np.random.default_rng(seed)
    for it in range(1, max_iter + 1):
        moves = _sweep(rng.permutation(len(X)), X, labels, sums, nk)
        centers = sums / np.maximum(nk, 1.0)[:, None]
        if callback is not None:
            callback(it, labels, centers)
        if moves == 0:
            break
    return {"labels": labels, "centers": sums / np.maximum(nk, 1.0)[:, None], "iterations": it}
