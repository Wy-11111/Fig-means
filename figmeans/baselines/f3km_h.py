"""F3KM-H: our horizontal re-implementation of the fairness part of F3KM (Zhu et al., PACMMOD 2023).

F3KM is vertical (features split across parties) and uses block coordinate descent (BCDKM) plus
ADMM on the group-share constraints. Here the blocks are the clients' row sets (horizontal):
  for each client block (sequentially): with frozen means/counts, every point in the block picks
      the cluster minimising  dSSE + (rho/2) * d||N - Theta + U||_F^2   (N = cluster x group counts)
  after each block: refresh sums/counts;
  after each outer iteration: Theta = proj_[alpha_g n_k, beta_g n_k](N + U);  U += N - Theta.
This is our horizontal version, not the original F3KM code.

Cluster sums, sizes and the cluster x group counts are maintained incrementally while points move and
are recomputed exactly once per outer iteration.
"""
import numpy as np

from ..data import group_bounds
from ..metrics import sq_dists
from .common import init_kmeanspp, means

FLOAT_BYTES = 8


def _counts(labels, groups, k, R):
    N = np.zeros((k, R))
    np.add.at(N, (labels, groups), 1.0)
    return N


def fit(X, groups, k, *, seed=0, clients=None, bound="abs", eps=0.05, delta=0.2, rho0=1.0,
        rho_growth=1.0, nb=32, max_iter=20, callback=None, **_):
    X = np.ascontiguousarray(X, dtype=np.float64)
    n, d = X.shape
    R = int(groups.max()) + 1
    alpha, beta, _ = group_bounds(groups, bound, eps, delta)
    labels, centers = init_kmeanspp(X, k, seed)
    centers = means(X, labels, k, old=centers)
    clients = np.zeros(n, dtype=np.int64) if clients is None else clients
    M = int(clients.max()) + 1
    # BCD blocks of nb rows taken inside each client's row set (one communication per block)
    blocks = []
    for m in range(M):
        rows = np.flatnonzero(clients == m)
        blocks += [rows[s:s + nb] for s in range(0, len(rows), nb)]
    sse0 = float(sq_dists(X, centers)[np.arange(n), labels].sum())
    rho = rho0 * sse0 / n                      # scale ADMM penalty to per-point SSE
    rho_max = 20.0 * rho
    N = _counts(labels, groups, k, R)
    Theta = N.copy()
    U = np.zeros((k, R))
    comm = {"rounds": 0, "up_bytes": 0, "down_bytes": 0}
    for it in range(1, max_iter + 1):
        moves = 0
        # exact statistics once per outer iteration, then incremental updates inside the blocks
        sums = np.zeros((k, d))
        np.add.at(sums, labels, X)
        nk = np.bincount(labels, minlength=k).astype(np.float64)
        N = _counts(labels, groups, k, R)
        for blk in blocks:
            D = sq_dists(X[blk], centers)
            a = labels[blk]
            h = groups[blk]
            # exact single-point SSE change with implicit means (frozen within the block)
            da = D[np.arange(len(blk)), a] * nk[a] / np.maximum(nk[a] - 1.0, 1e-12)
            db = D * (nk / (nk + 1.0))[None, :]
            gain = db - da[:, None]
            # ADMM penalty change: N[a,h] -= 1, N[b,h] += 1
            Z = N - Theta + U
            pen_a = 0.5 * rho * ((Z[a, h] - 1.0) ** 2 - Z[a, h] ** 2)
            pen_b = 0.5 * rho * ((Z[:, h].T + 1.0) ** 2 - Z[:, h].T ** 2)
            gain = gain + pen_a[:, None] + pen_b
            gain[np.arange(len(blk)), a] = 0.0
            gain[nk[a] <= 1.0, :] = 0.0
            b = gain.argmin(1)
            cand = np.flatnonzero(gain[np.arange(len(blk)), b] < -1e-12)
            # apply best gains first; re-evaluate the penalty part with the counts updated so far,
            # otherwise all rows of a block chase the same count gap and overshoot
            Zc = Z.copy()
            sse_gain = db - da[:, None]
            for p in cand[np.argsort(gain[cand, b[cand]])]:
                src, dst, hp = labels[blk[p]], b[p], h[p]
                if nk[src] <= 1.0:
                    continue
                pen = 0.5 * rho * ((Zc[src, hp] - 1.0) ** 2 - Zc[src, hp] ** 2
                                   + (Zc[dst, hp] + 1.0) ** 2 - Zc[dst, hp] ** 2)
                if sse_gain[p, dst] + pen < -1e-12:
                    nk[src] -= 1.0
                    nk[dst] += 1.0
                    Zc[src, hp] -= 1.0
                    Zc[dst, hp] += 1.0
                    N[src, hp] -= 1.0
                    N[dst, hp] += 1.0
                    sums[src] -= X[blk[p]]
                    sums[dst] += X[blk[p]]
                    labels[blk[p]] = dst
                    moves += 1
            nz = nk > 0
            centers = centers.copy()
            centers[nz] = sums[nz] / nk[nz, None]
            comm["rounds"] += 1
            comm["down_bytes"] += (k * d + k + 2 * k * R) * FLOAT_BYTES
            comm["up_bytes"] += (k * d + k + k * R) * FLOAT_BYTES
        centers = means(X, labels, k, old=centers)          # exact means at the end of the sweep
        N = _counts(labels, groups, k, R)
        nkc = N.sum(1, keepdims=True)
        Theta = np.clip(N + U, alpha[None, :] * nkc, beta[None, :] * nkc)
        U = U + N - Theta
        # standard ADMM practice: increase the penalty gradually (scaled dual rescaled accordingly)
        new_rho = min(rho * rho_growth, rho_max)
        U *= rho / new_rho
        rho = new_rho
        if callback is not None:
            callback(it, labels, centers)
        if moves == 0 and np.abs(N - Theta).max() < 0.5:
            break
    return {"labels": labels, "centers": centers, "iterations": it, "comm": comm}
