"""Fig-means: k-means with a group regularization term and larger weights for distant data points.

Loss
    J(Z, C) = (1/N) * sum_i f(u_i) + lam_g * G(Z)
    u_i  = ||x_i - c_{z_i}||^2 / s0^2        squared distance to the own centroid, divided by the mean squared
                                             distance of the data points to their mean (s0^2)
    w(u) = 1 + gamma * ln(1 + [u - tau]_+)   weight of a data point; it grows beyond the threshold tau
    f(u) = u + gamma * psi([u - tau]_+),  psi(t) = (1 + t) ln(1 + t) - t,  so that f'(u) = w(u)
    G(Z) = 1/(K R) * sum_{k,g} max(0, alpha_g - p_gk, p_gk - beta_g)^2
                                             group regularization term: squared violation of the bounds
                                             [alpha_g, beta_g] by the proportion p_gk of group g in cluster k

Every round alternates two steps, and neither of them increases J.

Reassignment step (centroids fixed)
    Moving data point i of group g from cluster a to cluster b changes J by
        dJ = (f(u_ib) - f(u_ia)) / N + lam_g / (K R) * [dV_a(-g) + dV_b(+g)].
    The second part depends only on the group counts and on the kind of the move (a, b, g), so among the moves of
    one kind the one with the smallest first part (its distance part) is the best. `build_buckets` sorts the moves
    of every kind once per round (a bucket holds the moves of one kind), and `greedy_moves` repeatedly applies the
    move with the most negative dJ among the cheapest moves of all kinds until no move has dJ < 0. A data point
    moves at most once per round, and no cluster is emptied.

Centroid shift step (assignments fixed)
    `_refine` shifts every centroid toward the weighted centroid of its cluster and halves the step until the
    sufficient-decrease (Armijo) condition holds on the loss; a step that still fails is not taken.

Modes of `fit`
    mode="central"   all data points on one server (Algorithm 1 of the paper).
    mode="parallel"  simulated horizontal federated learning, HFL (Algorithms 2 and 3). Every client sorts the
                     moves of its own data points and uploads only the `m_top` smallest distance parts of every
                     kind (its shortlist: scalars, no raw data). The server merges the shortlists, approves moves
                     with the exact global counts (`greedy_moves`), and returns how many moves of every kind each
                     client makes. This exchange is repeated up to `sel_rounds` times per round, and every approved
                     move has dJ < 0. `server_select=False` is the ablation without the verification by the
                     server: every client approves its own moves with the counts from the start of the round,
                     and all moves are merged.

The HFL is simulated on one machine. The initial centroids (k-means++), s0^2 and tau are computed from all data
points before the first round, and the communication counters (`comm`) start with the first round.
"""
import time

import numpy as np
from numba import njit
from sklearn.cluster import kmeans_plusplus

from .data import group_bounds
from .metrics import max_d, prop_gap, sq_dists, sse

FLOAT_BYTES = 8


# ----------------------------------------------------------------------------- cost / weight
def f_cost(u, gamma, tau):
    t = np.maximum(0.0, u - tau)
    return u + gamma * ((1.0 + t) * np.log1p(t) - t)


def weight(u, gamma, tau):
    return 1.0 + gamma * np.log1p(np.maximum(0.0, u - tau))


# ----------------------------------------------------------------------------- numba kernels
@njit(cache=True)
def _cluster_g(cnt, n, alpha, beta):
    s = 0.0
    for gg in range(alpha.shape[0]):
        p = cnt[gg] / n
        v = 0.0
        if alpha[gg] - p > v:
            v = alpha[gg] - p
        if p - beta[gg] > v:
            v = p - beta[gg]
        s += v * v
    return s


@njit(cache=True)
def _all_g(ngk, nk, alpha, beta):
    K = nk.shape[0]
    out = np.zeros(K)
    for k in range(K):
        if nk[k] > 0:
            out[k] = _cluster_g(ngk[k], nk[k], alpha, beta)
    return out


# ----------------------------------------------------------------------------- helpers
def _counts(labels, groups, K, R):
    nk = np.bincount(labels, minlength=K).astype(np.float64)
    ngk = np.zeros((K, R))
    np.add.at(ngk, (labels, groups), 1.0)
    return nk, ngk


def group_penalty(nk, ngk, alpha, beta):
    K, R = ngk.shape
    return float(_all_g(ngk, nk, alpha, beta).sum() / (K * R))


def objective(X, labels, centers, groups, s0sq, gamma, tau, lam_g, alpha, beta):
    K = len(centers)
    R = len(alpha)
    u = np.einsum("ij,ij->i", X - centers[labels], X - centers[labels]) / s0sq
    nk, ngk = _counts(labels, groups, K, R)
    return float(f_cost(u, gamma, tau).mean() + lam_g * group_penalty(nk, ngk, alpha, beta))


def _refine(X, labels, centers, s0sq, gamma, tau, N, inner_iter, tol=1e-9, max_trials_bt=30,
            sigma=1e-4):
    """Centroid shift step. Returns (max centre shift, #inner iterations, max backtracking trials per
    inner iteration summed over iterations).

    For every cluster: weighted-mean direction d = c~ - c, then Armijo backtracking from eta = 1,
    halving at most `max_trials_bt` times.  A step is committed only if the Armijo condition holds
    on the true loss; otherwise the centre is kept (paper, Algorithm 1)."""
    shift = 0.0
    rounds = 0
    trials_total = 0
    K = len(centers)
    members = [np.flatnonzero(labels == k) for k in range(K)]
    for it in range(inner_iter):
        any_move = False
        max_trials = 0
        for k in range(K):
            idx = members[k]
            if len(idx) == 0:
                continue
            Xi = X[idx]
            c = centers[k]
            diff = Xi - c
            u = np.einsum("ij,ij->i", diff, diff) / s0sq
            w = weight(u, gamma, tau)
            W = w.sum()
            cw = (w[:, None] * Xi).sum(0) / W
            dvec = cw - c
            dn = float(np.dot(dvec, dvec))
            if dn < tol * tol:
                continue
            f0 = f_cost(u, gamma, tau).sum() / N
            slope = -(2.0 * W / (N * s0sq)) * dn          # grad . dvec  (< 0)
            eta, trials, ok = 1.0, 0, False
            while trials < max_trials_bt:
                cn = c + eta * dvec
                dd = Xi - cn
                fn = f_cost(np.einsum("ij,ij->i", dd, dd) / s0sq, gamma, tau).sum() / N
                trials += 1
                if fn <= f0 + sigma * eta * slope:
                    ok = True
                    break
                eta *= 0.5
            if ok:
                centers[k] = cn
                shift = max(shift, eta * np.sqrt(dn))
                any_move = True
            max_trials = max(max_trials, trials)
        rounds += 1
        trials_total += max_trials
        if not any_move:
            break
    return shift, rounds, trials_total


def _init(X, K, seed, init_lloyd):
    centers, _ = kmeans_plusplus(X, K, random_state=seed)
    centers = centers.astype(np.float64)
    labels = sq_dists(X, centers).argmin(1)
    for _ in range(init_lloyd):
        for k in range(K):
            m = labels == k
            if m.any():
                centers[k] = X[m].mean(0)
        labels = sq_dists(X, centers).argmin(1)
    # repair empty clusters: move the farthest point of a cluster that still has >= 2 points
    for k in range(K):
        if not np.any(labels == k):
            nk = np.bincount(labels, minlength=K)
            dist = np.einsum("ij,ij->i", X - centers[labels], X - centers[labels])
            dist[nk[labels] < 2] = -1.0
            far = int(np.argmax(dist))
            labels[far] = k
            centers[k] = X[far]
    return labels, centers


# ----------------------------------------------------------------------------- buckets
def build_buckets(idx, labels, groups, cost, K, R, m_top=0):
    """Sorted candidate lists for the points `idx`. Bucket q = (a*K + b)*R + g.

    Returns cand_i (point ids), cand_d (deltas, ascending inside a bucket), start, length."""
    nb = K * K * R
    start = np.zeros(nb, dtype=np.int64)
    length = np.zeros(nb, dtype=np.int64)
    if idx.size == 0:
        return np.zeros(0, np.int64), np.zeros(0), start, length
    lab = labels[idx]
    grp = groups[idx]
    parts_i, parts_d = [], []
    pos = 0
    for a in range(K):
        for g in range(R):
            sel = idx[(lab == a) & (grp == g)]
            if sel.size == 0:
                continue
            base = cost[sel, a]
            for b in range(K):
                if b == a:
                    continue
                q = (a * K + b) * R + g
                d = cost[sel, b] - base
                if 0 < m_top < d.size:
                    part = np.argpartition(d, m_top)[:m_top]
                    order = part[np.argsort(d[part], kind="stable")]
                else:
                    order = np.argsort(d, kind="stable")
                parts_i.append(sel[order])
                parts_d.append(d[order])
                start[q] = pos
                length[q] = order.size
                pos += order.size
    return np.concatenate(parts_i), np.concatenate(parts_d), start, length


def merge_buckets(lists, K, R):
    """Merge per-client candidate lists bucket by bucket (server side)."""
    nb = K * K * R
    start = np.zeros(nb, dtype=np.int64)
    length = np.zeros(nb, dtype=np.int64)
    parts_i, parts_d = [], []
    pos = 0
    for q in range(nb):
        ii = [ci[s[q]:s[q] + ln[q]] for ci, cd, s, ln in lists if ln[q] > 0]
        if not ii:
            continue
        dd = [cd[s[q]:s[q] + ln[q]] for ci, cd, s, ln in lists if ln[q] > 0]
        ii = np.concatenate(ii)
        dd = np.concatenate(dd)
        order = np.argsort(dd, kind="stable")
        parts_i.append(ii[order])
        parts_d.append(dd[order])
        start[q] = pos
        length[q] = order.size
        pos += order.size
    if not parts_i:
        return np.zeros(0, np.int64), np.zeros(0), start, length
    return np.concatenate(parts_i), np.concatenate(parts_d), start, length


@njit(cache=True)
def greedy_moves(cand_i, cand_d, start, length, K, R, labels, groups, nk, ngk, alpha, beta,
                 lam_norm, moved):
    """Apply the most negative dJ among the bucket heads until none is negative.

    Mutates labels, nk, ngk, moved. Returns (#moves, total dJ)."""
    nb = K * K * R
    ptr = np.zeros(nb, dtype=np.int64)
    gk = _all_g(ngk, nk, alpha, beta)
    ga_minus = np.zeros((K, R))
    gb_plus = np.zeros((K, R))
    tmp = np.empty(R)
    for c in range(K):
        for g in range(R):
            for r in range(R):
                tmp[r] = ngk[c, r]
            tmp[g] -= 1.0
            ga_minus[c, g] = _cluster_g(tmp, nk[c] - 1.0, alpha, beta) if nk[c] > 1.0 else 0.0
            tmp[g] += 2.0
            gb_plus[c, g] = _cluster_g(tmp, nk[c] + 1.0, alpha, beta)
    moves = 0
    total = 0.0
    while True:
        best = -1e-15
        bq = -1
        bi = -1
        for a in range(K):
            if nk[a] <= 1.0:
                continue
            for b in range(K):
                if b == a:
                    continue
                for g in range(R):
                    q = (a * K + b) * R + g
                    p = ptr[q]
                    ln = length[q]
                    s = start[q]
                    while p < ln:
                        i = cand_i[s + p]
                        if moved[i] or labels[i] != a:
                            p += 1
                        else:
                            break
                    ptr[q] = p
                    if p >= ln:
                        continue
                    dj = cand_d[s + p] + lam_norm * (ga_minus[a, g] - gk[a] + gb_plus[b, g] - gk[b])
                    if dj < best:
                        best = dj
                        bq = q
                        bi = cand_i[s + p]
        if bq < 0:
            break
        a = labels[bi]
        g = groups[bi]
        b = (bq // R) % K
        gk[a] = ga_minus[a, g]
        gk[b] = gb_plus[b, g]
        labels[bi] = b
        moved[bi] = True
        nk[a] -= 1.0
        nk[b] += 1.0
        ngk[a, g] -= 1.0
        ngk[b, g] += 1.0
        for c in (a, b):
            for gg in range(R):
                for r in range(R):
                    tmp[r] = ngk[c, r]
                tmp[gg] -= 1.0
                ga_minus[c, gg] = _cluster_g(tmp, nk[c] - 1.0, alpha, beta) if nk[c] > 1.0 else 0.0
                tmp[gg] += 2.0
                gb_plus[c, gg] = _cluster_g(tmp, nk[c] + 1.0, alpha, beta)
        moves += 1
        total += best
    return moves, total


# ----------------------------------------------------------------------------- main entry
def fit(X, groups, k, *, clients=None, mode="parallel", lam_g=1000.0, gamma=5.0, tau_q=0.8,
        bound="abs", eps=0.05, delta=0.2, max_iter=20, inner_iter=5, init_lloyd=0, seed=0,
        callback=None, record_history=True, warm=0, m_top=32, sel_rounds=3, server_select=True,
        **_):
    """Run Fig-means and return the clustering.

    X        (N, d) array of standardized attributes
    groups   (N,) integer ids 0..R-1 of the groups of the protected attribute (used only for counting)
    k        number of clusters K
    clients  (N,) integer client ids 0..M-1; None puts all data points on one client
    mode     "parallel" = simulated HFL, "central" = all data points on one server
    lam_g    weight of the group regularization term (lambda_G)
    gamma    growth of the weights of distant data points
    tau_q    the threshold tau is this quantile of the initial values of u_i
    bound, eps, delta   bounds on the group proportions, see data.group_bounds
    max_iter      maximum number of rounds
    inner_iter    maximum number of steps of a centroid per round (T)
    m_top         shortlist length per kind of move and client (Q); 0 = unlimited
    sel_rounds    maximum number of shortlist exchanges per round (S)
    server_select False = ablation without the verification by the server
    warm          number of first rounds without the fairness terms (0 in the paper)
    init_lloyd    number of Lloyd iterations after k-means++ (0 in the paper)
    callback(it, labels, centers) is called after every round.

    Returns a dict: labels, centers, history (J, SSE, largest proportion gap, ... after every round), comm
    (communication rounds and bytes of the whole run), tau, s0sq, iterations, stop_reason, time.
    """
    t_start = time.perf_counter()
    X = np.ascontiguousarray(X, dtype=np.float64)
    groups = np.asarray(groups, dtype=np.int64)
    N, d = X.shape
    R = int(groups.max()) + 1
    alpha, beta, _ = group_bounds(groups, bound, eps, delta)
    rng = np.random.default_rng(seed)
    labels, centers = _init(X, k, seed, init_lloyd)
    labels = labels.astype(np.int64)
    s0sq = float(np.einsum("ij,ij->i", X - X.mean(0), X - X.mean(0)).mean())
    if not s0sq > 0.0:
        s0sq = 1.0

    def tau_now():
        u0 = np.einsum("ij,ij->i", X - centers[labels], X - centers[labels]) / s0sq
        return float(np.quantile(u0, tau_q))

    tau = tau_now()
    if clients is None:
        clients = np.zeros(N, dtype=np.int64)
    clients = np.asarray(clients, dtype=np.int64)
    M = int(clients.max()) + 1
    client_idx = [np.flatnonzero(clients == m) for m in range(M)]
    comm = {"rounds": 0, "up_bytes": 0, "down_bytes": 0, "accepted": 0, "rejected": 0}
    history = []

    def objective(lam, gam):
        u = np.einsum("ij,ij->i", X - centers[labels], X - centers[labels]) / s0sq
        nk_, ngk_ = _counts(labels, groups, k, R)
        return float(f_cost(u, gam, tau).mean() + lam * group_penalty(nk_, ngk_, alpha, beta))

    def snap(it, moves, t_iter, lam, gam):
        if record_history:
            history.append({"iter": it, "J": objective(lam, gam), "sse": sse(X, labels, centers),
                            "prop_gap": prop_gap(labels, groups, k, R), "max_d": max_d(X, labels, centers),
                            "moves": moves, "iter_time": t_iter})

    snap(0, 0, 0.0, lam_g if warm == 0 else 0.0, gamma if warm == 0 else 0.0)
    stop_reason = "budget"
    it = 0
    for it in range(1, max_iter + 1):
        t0 = time.perf_counter()
        fair_on = it > warm
        if warm > 0 and it == warm + 1:
            tau = tau_now()
        lam = lam_g if fair_on else 0.0
        gam = gamma if fair_on else 0.0
        lam_norm = lam / (k * R)
        cost = f_cost(sq_dists(X, centers) / s0sq, gam, tau) / N
        nk, ngk = _counts(labels, groups, k, R)
        moved = np.zeros(N, dtype=np.bool_)
        moves = 0
        if mode == "central":
            ci, cd, s, ln = build_buckets(np.arange(N), labels, groups, cost, k, R)
            moves, _ = greedy_moves(ci, cd, s, ln, k, R, labels, groups, nk, ngk, alpha, beta, lam_norm, moved)
        elif mode == "parallel" and server_select:
            for _r in range(sel_rounds):
                lists = []
                up = 0
                for m in range(M):
                    idx = client_idx[m][~moved[client_idx[m]]]
                    lst = build_buckets(idx, labels, groups, cost, k, R, m_top)
                    lists.append(lst)
                    up += int(lst[3].sum())
                ci, cd, s, ln = merge_buckets(lists, k, R)
                mv, _ = greedy_moves(ci, cd, s, ln, k, R, labels, groups, nk, ngk, alpha, beta, lam_norm, moved)
                comm["rounds"] += 1
                comm["down_bytes"] += M * (k * d + k * R) * FLOAT_BYTES + M * k * k * R * 4
                comm["up_bytes"] += up * FLOAT_BYTES
                comm["accepted"] += mv
                moves += mv
                if mv == 0:
                    break
        elif mode == "parallel":                      # ablation: no server selection
            nk0, ngk0 = nk.copy(), ngk.copy()
            new_labels = labels.copy()
            for m in range(M):
                lab_m = labels.copy()
                nk_m, ngk_m = nk0.copy(), ngk0.copy()
                mv_m = np.zeros(N, dtype=np.bool_)
                ci, cd, s, ln = build_buckets(client_idx[m], labels, groups, cost, k, R)
                mv, _ = greedy_moves(ci, cd, s, ln, k, R, lab_m, groups, nk_m, ngk_m, alpha, beta, lam_norm, mv_m)
                new_labels[client_idx[m]] = lab_m[client_idx[m]]
                moves += mv
            nk_new = np.bincount(new_labels, minlength=k)
            if nk_new.min() >= 1:
                labels[:] = new_labels
            comm["rounds"] += 1
            comm["down_bytes"] += M * (k * d + k * R) * FLOAT_BYTES
            comm["up_bytes"] += M * (1 + k * R) * FLOAT_BYTES
        else:
            raise ValueError(mode)

        shift, ref_rounds, trials = _refine(X, labels, centers, s0sq, gam, tau, N, inner_iter)
        if mode != "central":
            comm["rounds"] += ref_rounds + trials
            comm["up_bytes"] += M * (ref_rounds * k * (d + 1) + trials * k) * FLOAT_BYTES
            comm["down_bytes"] += M * (ref_rounds + trials) * k * d * FLOAT_BYTES
        snap(it, moves, time.perf_counter() - t0, lam, gam)
        if callback is not None:
            callback(it, labels, centers)
        if moves == 0 and shift < 1e-7 and fair_on:
            stop_reason = "tolerance"
            break

    return {"labels": labels, "centers": centers, "history": history, "comm": comm, "tau": tau,
            "s0sq": s0sq, "iterations": it, "stop_reason": stop_reason,
            "time": time.perf_counter() - t_start}
