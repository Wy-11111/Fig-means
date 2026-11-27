"""CDCS (Chhaya et al., AISTATS 2022), simplified re-implementation: individually fair clustering on a coreset.

Individual fairness is the neighbourhood-radius notion of Jung et al.: r(x) is the distance from x to its
ceil(n/k)-th nearest neighbour, and a solution is fair with dilation delta if every point has a centre within
delta * r(x). Centres are data points.

1) coreset by sensitivity sampling with respect to k random seed points;
2) greedy start on the coreset: scan the points in increasing r and open x if no centre lies within 2 r(x);
   fill up to k centres by farthest-first;
3) local search on the weighted k-means cost of the coreset: single swaps that keep the fairness with the given
   dilation.

The radii need the ceil(n/k) nearest neighbours of every coreset point, and the coreset is a fixed fraction of the
data, so the memory grows quadratically with n. `max_n` is the size limit beyond which the method is not run
(raises ResourceLimit, which the experiments report as OOM).
"""
import math

import numpy as np

from ..metrics import neighborhood_radius, sq_dists
from .common import ResourceLimit, nearest


def _check(n, max_n, name):
    if n > max_n:
        raise ResourceLimit(f"{name}: n={n} exceeds max_n={max_n} (O(n^2) memory)")


def _jkl_idx(X, r, k):
    order = np.argsort(r)
    chosen = [order[0]]
    for i in order[1:]:
        dmin = np.sqrt(((X[chosen] - X[i]) ** 2).sum(1)).min()
        if dmin > 2.0 * r[i]:
            chosen.append(i)
            if len(chosen) == k:
                break
    chosen = list(chosen)
    if len(chosen) < k:                       # farthest-first fill
        dmin = np.sqrt(sq_dists(X, X[chosen]).min(1))
        while len(chosen) < k:
            j = int(dmin.argmax())
            chosen.append(j)
            dmin = np.minimum(dmin, np.sqrt(((X - X[j]) ** 2).sum(1)))
    return np.array(chosen[:k])


def _local_search(X, r, k, start_idx, rng, dilation, swaps, w=None):
    n = len(X)
    w = np.ones(n) if w is None else w
    idx = list(start_idx)
    D = sq_dists(X, X[idx])                   # n x k squared distances
    cost = float((w * D.min(1)).sum())
    limit = (dilation * r) ** 2
    for _ in range(swaps):
        out = int(rng.integers(k))
        contrib = w * D.min(1)
        cand = int(rng.choice(n, p=contrib / contrib.sum())) if contrib.sum() > 0 else int(rng.integers(n))
        if cand in idx:
            continue
        col = ((X - X[cand]) ** 2).sum(1)
        D2 = D.copy()
        D2[:, out] = col
        dmin = D2.min(1)
        if np.all(dmin <= limit + 1e-12):
            c2 = float((w * dmin).sum())
            if c2 < cost * (1 - 1e-6):
                idx[out], D, cost = cand, D2, c2
    return np.array(idx)


def fit(X, groups, k, *, seed=0, coreset_frac=0.1, dilation=3.0, swaps=300, max_n=200000, **_):
    n = len(X)
    _check(n, max_n, "CDCS")
    rng = np.random.default_rng(seed)
    m = max(10 * k, int(math.ceil(coreset_frac * n)))
    m = min(m, n)
    # sensitivity sampling w.r.t. a k-means++ style seed set
    seeds = rng.choice(n, k, replace=False)
    dmin = sq_dists(X, X[seeds]).min(1)
    p = 0.5 / n + 0.5 * dmin / max(dmin.sum(), 1e-12)
    p = p / p.sum()
    S = rng.choice(n, m, replace=False, p=p)
    w = 1.0 / (m * p[S])
    Xs = X[S]
    r = neighborhood_radius(Xs, k)            # radii on the coreset
    start = _jkl_idx(Xs, r, k)
    idx = _local_search(Xs, r, k, start, rng, dilation, swaps, w=w)
    centers = Xs[idx].copy()
    return {"labels": nearest(X, centers), "centers": centers, "iterations": 1}
