"""TKM (Zhu et al., PVLDB 2026), simplified re-implementation.

Objective per cluster: tilted SSE  (1/t) log( mean_i exp(t ||x_i - c_j||^2) ).
Assignment: nearest centre.  Refinement: `epochs` gradient steps per outer iteration with weights
softmax(t * d_i) inside each cluster, computed from all members of the cluster (`batch_frac` switches
to a random mini-batch per cluster, which our experiments do not use).  Defaults follow the effectiveness
setting of the TKM paper (t=0.1, lr=0.05, 5 epochs); the number of outer iterations is capped by max_iter.

Scale: TKM assumes normalised data, where squared distances are small and t=0.1 tilts mildly.  Our
features are z-scores, so outliers can have squared distances in the hundreds and exp(t*d) would put
all weight on one point.  We therefore tilt the scale-free distance d / s0^2 (s0^2 = mean squared
distance to the data mean, i.e. the data are viewed at unit total variance, as in Fig-means).  This is
the same as running TKM on X / s0; the centre step in the original units is unchanged.
"""
import numpy as np

from .common import init_kmeanspp, nearest


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def fit(X, groups, k, *, seed=0, t=0.1, lr=0.05, epochs=5, max_iter=20, batch_frac=None,
        callback=None, **_):
    X = np.ascontiguousarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    labels, centers = init_kmeanspp(X, k, seed)
    s0sq = float(np.einsum("ij,ij->i", X - X.mean(0), X - X.mean(0)).mean())
    for it in range(1, max_iter + 1):
        labels = nearest(X, centers)
        old = centers.copy()
        for _e in range(epochs):
            for j in range(k):
                idx = np.flatnonzero(labels == j)
                if len(idx) == 0:
                    continue
                if batch_frac is not None:
                    m = max(1, int(np.ceil(batch_frac * len(idx))))
                    idx = rng.choice(idx, m, replace=False)
                diff = centers[j] - X[idx]
                dsq = np.einsum("ij,ij->i", diff, diff)
                w = _softmax(t * dsq / s0sq)
                centers[j] = centers[j] - lr * 2.0 * (w[:, None] * diff).sum(0)
        if callback is not None:
            callback(it, labels, centers)
        if np.abs(centers - old).max() < 1e-7 and np.array_equal(labels, nearest(X, centers)):
            break
    return {"labels": nearest(X, centers), "centers": centers, "iterations": it}
