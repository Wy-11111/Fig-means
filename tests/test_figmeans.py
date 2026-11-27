"""Correctness checks on synthetic data. Run:  python tests/test_figmeans.py   (or: pytest tests)

1. f'(u) == w(u): the cost of a data point is the integral of its weight;
2. the change of the loss predicted by the reassignment step equals the true change of J;
3. J never increases over the rounds, on one server and in the simulated HFL;
4. with unlimited shortlists and one exchange per round, the simulated HFL returns the same clustering as one server;
5. every algorithm returns K centroids and one label per data point.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figmeans import core, data, metrics, registry  # noqa: E402

M, ALPHA = 5, 0.5


def test_derivative():
    u = np.linspace(0, 6, 4001)
    num = np.gradient(core.f_cost(u, 1.3, 0.7), u)
    assert np.allclose(num[1:-1], core.weight(u, 1.3, 0.7)[1:-1], atol=2e-3)


def test_predicted_change():
    X, g = data.synthetic(n=3000, d=4, k_true=6, n_groups=2, seed=1)
    k, N = 8, len(X)
    alpha, beta, _ = data.group_bounds(g, "abs", 0.05, 0.2)
    R = int(g.max()) + 1
    labels, centers = core._init(X, k, 1, 0)
    labels = labels.astype(np.int64)
    s0sq = float(np.einsum("ij,ij->i", X - X.mean(0), X - X.mean(0)).mean())
    u0 = np.einsum("ij,ij->i", X - centers[labels], X - centers[labels]) / s0sq
    tau = float(np.quantile(u0, 0.8))
    lam, gam = 1000.0, 1.0
    J0 = core.objective(X, labels, centers, g, s0sq, gam, tau, lam, alpha, beta)
    cost = core.f_cost(metrics.sq_dists(X, centers) / s0sq, gam, tau) / N
    nk, ngk = core._counts(labels, g, k, R)
    ci, cd, s, ln = core.build_buckets(np.arange(N), labels, g, cost, k, R)
    moves, dj = core.greedy_moves(ci, cd, s, ln, k, R, labels, g, nk, ngk, alpha, beta, lam / (k * R),
                                  np.zeros(N, dtype=np.bool_))
    J1 = core.objective(X, labels, centers, g, s0sq, gam, tau, lam, alpha, beta)
    assert moves > 0
    assert abs((J1 - J0) - dj) < 1e-9 * max(1.0, abs(J0)), (J1 - J0, dj)


def test_loss_never_increases():
    X, g = data.synthetic(n=3000, d=4, k_true=6, n_groups=2, seed=1)
    clients = data.dirichlet_partition(g, M, ALPHA, 1)
    for mode in ("central", "parallel"):
        out = core.fit(X, g, 8, clients=clients, mode=mode, lam_g=1000.0, gamma=1.0, seed=1)
        J = [h["J"] for h in out["history"]]
        assert all(b <= a + 1e-12 for a, b in zip(J, J[1:])), mode


def test_hfl_equals_one_server():
    X, g = data.synthetic(n=3000, d=4, k_true=6, n_groups=2, seed=1)
    clients = data.dirichlet_partition(g, M, ALPHA, 1)
    a = core.fit(X, g, 8, clients=clients, mode="central", lam_g=1000.0, gamma=1.0, seed=2)
    b = core.fit(X, g, 8, clients=clients, mode="parallel", lam_g=1000.0, gamma=1.0, seed=2, m_top=0, sel_rounds=1)
    assert np.array_equal(a["labels"], b["labels"])


def test_all_algorithms_run():
    X, g = data.synthetic(400, seed=5)
    clients = data.dirichlet_partition(g, 3, ALPHA, 0)
    for name in registry.ORDER:
        kw = dict(registry.DEFAULTS.get(name, {}))
        out = registry.METHODS[name](X, g, 5, seed=0, clients=clients, **kw)
        assert out["centers"].shape == (5, X.shape[1]), name
        assert out["labels"].shape == (400,), name


if __name__ == "__main__":
    for fn in [test_derivative, test_predicted_change, test_loss_never_increases, test_hfl_equals_one_server,
               test_all_algorithms_run]:
        fn()
        print("PASS", fn.__name__)
