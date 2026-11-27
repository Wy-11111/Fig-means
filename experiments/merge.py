"""Merge the per-job CSV files of a results folder into <folder>/merged/{main,iter,params,sweeps,ablation,runtime}.csv
and print a short summary (K = 10, averaged over the runs), so that the numbers can be checked before plotting.

    python experiments/merge.py [folder] [--quiet]        # folder defaults to results/
"""
import glob
import os
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
RES = os.path.abspath(ARGS[0]) if ARGS else os.path.join(ROOT, "results")
OUT = os.path.join(RES, "merged")
os.makedirs(OUT, exist_ok=True)


def merge(prefix):
    files = sorted(glob.glob(os.path.join(RES, f"{prefix}_*.csv")))
    files = [f for f in files if not os.path.basename(f).startswith("tune")]
    if prefix == "runtime":
        files = sorted(glob.glob(os.path.join(RES, "runtime*.csv")))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True, sort=False)
    df.to_csv(os.path.join(OUT, f"{prefix}.csv"), index=False)
    return df


def ratio(df):
    return df.max_d / np.sqrt(df.sse / df.n)


def summary(main):
    m = main[(main.status == "OK") & (main.k == 10)].copy()
    m["ratio"] = ratio(m)
    base = m[m.method == "CDKM"].set_index(["dataset", "seed"])[["sse", "ratio"]]
    m = m.join(base, on=["dataset", "seed"], rsuffix="_cdkm")
    m["sse_pct"] = (m.sse / m.sse_cdkm - 1) * 100
    m["ratio_red_pct"] = (1 - m.ratio / m.ratio_cdkm) * 100      # reduction vs CDKM, higher is better
    t = m.groupby(["dataset", "method"]).agg(gap=("prop_gap", "mean"), sse_pct=("sse_pct", "mean"),
                                              ratio_red=("ratio_red_pct", "mean"), seeds=("seed", "nunique"))
    print(t.round(3).to_string())


if __name__ == "__main__":
    out = {p: merge(p) for p in ["main", "iter", "params", "sweeps", "ablation", "runtime"]}
    for p, df in out.items():
        print(p, None if df is None else df.shape)
    if os.path.exists(os.path.join(RES, "choice.json")):          # the plotting script reads it from merged/
        shutil.copyfile(os.path.join(RES, "choice.json"), os.path.join(OUT, "choice.json"))
    if out["main"] is not None and "--quiet" not in sys.argv:
        summary(out["main"])
