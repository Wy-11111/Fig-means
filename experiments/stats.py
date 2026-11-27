"""Numbers quoted in the text of the paper, computed from <folder>/merged and saved to <folder>/stats.txt.

    python experiments/stats.py [folder]        # folder defaults to results/
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "results")
R = os.path.join(RES, "merged")
out = []


def p(*a):
    s = " ".join(str(x) for x in a)
    out.append(s)
    print(s)


def ratio(d):
    return d.max_d / np.sqrt(d.sse / d.n)


m = pd.read_csv(os.path.join(R, "main.csv"))
m = m[(m.status == "OK") & (m.n_clusters_used == m.k)].copy()
ref = m[m.method == "CDKM"].set_index(["dataset", "seed", "k"])
key = list(zip(m.dataset, m.seed, m.k))
m["ratio"] = ratio(m)
m["sse_pct"] = (m.sse.values / ref.sse.loc[key].values - 1) * 100
m["red_pct"] = (1 - m.ratio.values / ratio(ref).loc[key].values) * 100
k10 = m[m.k == 10]
t = k10.groupby(["dataset", "method"])[["prop_gap", "sse_pct", "red_pct"]].mean()
p("== K=10, mean over 20 seeds (gap, SSE above CDKM %, ratio reduction %)")
p(t.round(3).to_string())
p("== mean over datasets")
p(t.groupby("method").mean().round(3).to_string())
sd = k10.groupby(["dataset", "method"])[["prop_gap", "sse_pct", "red_pct"]].std()
p("== std over seeds (K=10)")
p(sd.round(3).to_string())
g = m.groupby(["method", "k"]).prop_gap.mean().unstack()
p("== gap averaged over datasets, by K")
p(g.round(3).to_string())
p("rise K=3->10:", (g[10] - g[3]).round(3).to_dict())

it = pd.read_csv(os.path.join(R, "iter.csv"))
final = it.sort_values("iter").groupby(["dataset", "method", "seed"]).sse.last()
it["rel_final"] = it.sse.values / final.loc[list(zip(it.dataset, it.method, it.seed))].values - 1
first = it[it.rel_final <= 0.01].groupby(["dataset", "method", "seed"]).iter.min()
p("== rounds to first come within 1% of own final SSE (mean over datasets x seeds)")
p(first.groupby("method").mean().round(2).to_dict())
p(first.groupby(["dataset", "method"]).mean().unstack().round(1).to_string())
if "J" in it.columns:
    j = it[(it.method == "Ours") & it.J.notna()].sort_values("iter")
    mono = j.groupby(["dataset", "seed"]).J.apply(lambda s: bool((np.diff(s.values) <= 1e-12).all()))
    p("Ours J non-increasing in every run:", bool(mono.all()), f"({mono.sum()}/{len(mono)})")

a = pd.read_csv(os.path.join(R, "ablation.csv"))
a = a[a.status == "OK"].copy()
a["red"] = (1 - ratio(a) / a.base_ratio) * 100
a["sse_pct"] = (a.rel_error - 1) * 100
p("== ablation (K=10, 5 seeds), mean over datasets")
p(a.groupby("variant")[["prop_gap", "red", "sse_pct"]].mean().round(3).to_string())
p(a.groupby(["dataset", "variant"])[["prop_gap", "red", "sse_pct"]].mean().round(3).to_string())

q = pd.read_csv(os.path.join(R, "params.csv"))
q = q[q.status == "OK"].copy()
q["red"] = (1 - ratio(q) / q.base_ratio) * 100
q["sse_pct"] = (q.rel_error - 1) * 100
p("== parameters (K=10, 3 seeds)")
p(q.groupby(["param", "value", "dataset"])[["prop_gap", "red", "sse_pct"]].mean().round(3).to_string())

c = os.path.join(RES, "comm_measured.csv")
if os.path.exists(c):
    c = pd.read_csv(c)
    c["MB"] = (c.comm_up_bytes + c.comm_down_bytes) / 2 ** 20
    p("== measured communication (K=10, seed 100)")
    p(c.pivot_table(index=["dataset", "method"], columns="M", values=["comm_rounds", "MB"]).round(2).to_string())

rt = os.path.join(R, "runtime.csv")
if os.path.exists(rt):
    rt = pd.read_csv(rt)
    p("== running time (s), K=10, seed 100")
    p(rt.pivot_table(index="method", columns="dataset", values="time", aggfunc="first").round(2).to_string())
    p(rt[rt.status != "OK"][[c for c in ["dataset", "method", "status", "error"] if c in rt.columns]].to_string())

with open(os.path.join(RES, "stats.txt"), "w") as f:
    f.write("\n".join(out) + "\n")
