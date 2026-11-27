"""Experiment driver: every experiment of the paper is one command.

    python experiments/run.py tune                      # fairness weights on the validation subsets
    python experiments/run.py tune --methods Ours --tag _tau --grid experiments/grid_tau.json
    python experiments/run.py pareto                    # prints the validation results of every setting
    python experiments/run.py select --sse-cap 1.15     # applies the selection rule -> results/choice.json
    python experiments/run.py main                      # all algorithms, K = 3..10, 20 runs
    python experiments/run.py iter                      # metrics after every round (convergence)
    python experiments/run.py params                    # parameter sensitivity of Fig-means
    python experiments/run.py ablation                  # Fig-means without one component
    python experiments/run.py runtime --datasets Bank Census Creditcard Diabetes Census1990
    python experiments/run.py comm                      # communication for 2 to 50 clients

Common options: --datasets, --methods, --seeds, --tag (suffix of the output file, to split a command into jobs).
Results are appended to CSV files in results/; delete a file before repeating its command. Test runs use the
seeds 100 and above, and the validation subsets use the seeds 1000 to 1002, so the selection never sees a test run.
`QUICK=1` runs everything on a small synthetic dataset.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import append_rows, run_one, run_with_timeout  # noqa: E402
from config import ALPHA_DIRICHLET, BOUND, QUICK, RESULTS  # noqa: E402

from figmeans import data, metrics, registry  # noqa: E402

OUT = RESULTS
CHOICE = os.path.join(OUT, "choice.json")

DATASETS = ["Synthetic-3000"] if QUICK else ["Bank", "Census", "Creditcard", "Diabetes"]
MAIN_SEEDS = [100, 101] if QUICK else list(range(100, 120))
FEW_SEEDS = [100] if QUICK else [100, 101, 102]
ABL_SEEDS = [100] if QUICK else [100, 101, 102, 103, 104]
VAL_SEEDS = [1000] if QUICK else [1000, 1001, 1002]
K_LIST = [3, 10] if QUICK else list(range(3, 11))
K_MAIN, M, MAX_ITER = 10, 5, 20
RUNTIME_SIZE = {"Census1990": 20000 if QUICK else 1_000_000}
TIMEOUT = 120 if QUICK else 3600
METHODS = registry.ORDER
COMM_M = [2, 5] if QUICK else [2, 5, 10, 20, 50]
TUNE_GRID = {
    "Ours": {"lam_g": [100.0, 300.0, 1000.0, 3000.0], "gamma": [0.0, 0.5, 1.0, 2.0, 5.0], "warm": [0, 3]},
    "VFC": {"lam_v": [0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0]},
    "FairKM": {"lam_f": [10.0, 100.0, 1000.0, 1e4, 3e4, 1e5, 3e5]},
}
if QUICK:
    TUNE_GRID = {"Ours": {"lam_g": [300.0, 1000.0], "gamma": [0.0, 1.0], "warm": [0, 3]},
                 "VFC": {"lam_v": [1.0, 10.0]}, "FairKM": {"lam_f": [10.0, 1000.0]}}


def load_full(ds):
    X, g = data.load(ds)
    if ds in RUNTIME_SIZE:
        X, g = data.subsample(X, g, RUNTIME_SIZE[ds], 0)
    return X, g


def choice(required=True):
    if not os.path.exists(CHOICE):
        if required:
            raise SystemExit("results/choice.json missing: run `tune`, then `select`.")
        return {}
    with open(CHOICE) as f:
        return json.load(f)


def ov_for(name, ch, extra=None):
    ov = dict(ch.get(name, {}))
    ov["max_iter"] = MAX_ITER
    if extra:
        ov.update(extra)
    return ov


def max_d_ratio(row):
    return row["max_d"] / np.sqrt(row["sse"] / row["n"]) if row.get("status") == "OK" else np.nan


# ------------------------------------------------------------------------------------------ tune
def cmd_tune(args):
    names = args.methods or list(TUNE_GRID)
    if args.grid:                                   # another grid for Fig-means: a JSON file or a JSON string
        if os.path.exists(args.grid):
            with open(args.grid) as f:
                TUNE_GRID["Ours"] = json.load(f)
        else:
            TUNE_GRID["Ours"] = json.loads(args.grid)
    for ds in args.datasets:
        Xall, gall = data.load(ds)
        bound = BOUND.get(ds, "abs")
        size = min(5000, int(0.7 * len(Xall)))
        out = os.path.join(OUT, f"tune_{ds}{args.tag}.csv")
        for seed in VAL_SEEDS:
            X, g = data.subsample(Xall, gall, size, seed)
            clients = data.dirichlet_partition(g, M, ALPHA_DIRICHLET, seed)
            base, _ = run_one("CDKM", X, g, K_MAIN, seed, None, bound, {"max_iter": MAX_ITER})
            rows = [{**base, "dataset": ds, "rel_error": 1.0, "max_d_ratio": max_d_ratio(base)}]
            for name in names:
                grid = TUNE_GRID[name]
                for vals in itertools.product(*grid.values()):
                    ov = dict(zip(grid.keys(), vals))
                    row, _ = run_one(name, X, g, K_MAIN, seed, clients, bound, {**ov, "max_iter": MAX_ITER})
                    row.update(dataset=ds, setting=json.dumps(ov), rel_error=row.get("sse", np.nan) / base["sse"],
                               max_d_ratio=max_d_ratio(row), base_ratio=max_d_ratio(base))
                    rows.append(row)
            append_rows(out, rows)
            print(f"[tune] {ds} seed={seed} done", flush=True)


def _tune_df():
    files = [os.path.join(OUT, f) for f in os.listdir(OUT) if f.startswith("tune_") and f.endswith(".csv")]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df[df.status == "OK"]


def cmd_pareto(args):
    df = _tune_df()
    # CDKM rows appear once per tuning file (same subsets, same result); keep one per (dataset, seed)
    base = df[df.method == "CDKM"].groupby(["dataset", "seed"])["max_d_ratio"].first()
    for name in TUNE_GRID:
        d = df[df.method == name].copy()
        if d.empty:
            continue
        d["ratio_chg"] = d.apply(lambda r: r.max_d_ratio / base.loc[(r.dataset, r.seed)] - 1, axis=1)
        agg = d.groupby("setting").agg(rel_sse=("rel_error", "mean"), gap=("prop_gap", "mean"),
                                       ratio_chg=("ratio_chg", "mean"))
        per = d.pivot_table(index="setting", columns="dataset", values="prop_gap", aggfunc="mean")
        print(f"== {name}\n" + agg.join(per.add_prefix("gap_")).sort_values("rel_sse").round(4).to_string())


def cmd_select(args):
    df = _tune_df()
    ch, report = {}, []
    for name in TUNE_GRID:
        d = df[df.method == name]
        agg = d.groupby("setting")[["rel_error", "prop_gap", "max_d_ratio"]].mean()
        agg["runs"] = d.groupby("setting").size()
        ok = agg[agg.rel_error <= args.sse_cap]
        r1 = f"SSE <= {args.sse_cap} x CDKM"
        if ok.empty:
            ok, r1 = agg, f"no setting within {args.sse_cap} x CDKM SSE; rule 1 skipped"
        ok2 = ok[ok.prop_gap <= 1.1 * ok.prop_gap.min()]
        pick = ok2.sort_values(["max_d_ratio", "rel_error"]).index[0]
        ch[name] = json.loads(pick)
        report.append(f"== {name}: {r1}; kept {len(ok)} -> {len(ok2)}; chosen {pick}\n"
                      + agg.sort_values("prop_gap").round(4).to_string())
    with open(CHOICE, "w") as f:
        json.dump(ch, f, indent=1)
    with open(os.path.join(OUT, "choice_report.txt"), "w") as f:
        f.write("\n\n".join(report) + "\n")
    print("\n\n".join(report))
    print("choice:", ch)


# ------------------------------------------------------------------------------------------ test runs
def cmd_main(args):
    methods = args.methods or METHODS
    ch = choice(required=any(m in TUNE_GRID for m in methods))
    seeds = args.seeds or MAIN_SEEDS
    for ds in args.datasets:
        X, g = load_full(ds)
        bound = BOUND.get(ds, "abs")
        out = os.path.join(OUT, f"main_{ds}{args.tag}.csv")
        for seed in seeds:
            clients = data.dirichlet_partition(g, M, ALPHA_DIRICHLET, seed)
            for k in K_LIST:
                rows = []
                for name in methods:
                    row, _ = run_one(name, X, g, k, seed, clients, bound, ov_for(name, ch))
                    row["dataset"] = ds
                    rows.append(row)
                    print(f"[main] {ds} seed={seed} k={k} {name:8s} {row['status']} t={row.get('time', 0):.1f}s",
                          flush=True)
                append_rows(out, rows)


def cmd_iter(args):
    ch = choice()
    for ds in args.datasets:
        X, g = load_full(ds)
        bound = BOUND.get(ds, "abs")
        out = os.path.join(OUT, f"iter_{ds}.csv")
        for seed in args.seeds or FEW_SEEDS:
            clients = data.dirichlet_partition(g, M, ALPHA_DIRICHLET, seed)
            for name in registry.ITERATIVE:
                traj = []

                def cb(it, labels, centers, traj=traj, X=X, g=g):
                    traj.append({"iter": it, "sse": metrics.sse(X, labels, centers),
                                 "prop_gap": metrics.prop_gap(labels, g, K_MAIN),
                                 "max_d": metrics.max_d(X, labels, centers)})

                row, out_fit = run_one(name, X, g, K_MAIN, seed, clients, bound, ov_for(name, ch), callback=cb)
                if out_fit is not None and name == "Ours":            # objective J per round (Theorem 1)
                    for t, h in zip(traj, out_fit["history"][1:]):
                        t["J"] = h["J"]
                if traj:
                    last = traj[-1]
                    while len(traj) < MAX_ITER:
                        traj.append({**last, "iter": len(traj) + 1})
                append_rows(out, [{**t, "dataset": ds, "method": name, "seed": seed, "n": len(X)}
                                  for t in traj[:MAX_ITER]])
                print(f"[iter] {ds} seed={seed} {name:8s} {row['status']} rounds={len(traj)}", flush=True)


def _with(values, v):
    return sorted(set(values) | {v})


def cmd_params(args):
    ch = choice()
    o = ch["Ours"]
    sweep = {"lam_g": _with([0.0, 30.0, 100.0, 300.0, 1000.0, 3000.0], o["lam_g"]),
             "gamma": _with([0.0, 0.5, 1.0, 2.0, 5.0, 10.0], o["gamma"]),
             "eps": [0.02, 0.05, 0.1, 0.2]}
    base_sw = {"VFC": ("lam_v", _with([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0], ch["VFC"]["lam_v"])),
               "FairKM": ("lam_f", _with([0.0, 10.0, 100.0, 1000.0, 1e4, 3e4, 1e5, 3e5], ch["FairKM"]["lam_f"]))}
    for ds in args.datasets:
        X, g = load_full(ds)
        bound = BOUND.get(ds, "abs")
        for seed in args.seeds or FEW_SEEDS:
            clients = data.dirichlet_partition(g, M, ALPHA_DIRICHLET, seed)
            base, _ = run_one("CDKM", X, g, K_MAIN, seed, None, bound, {"max_iter": MAX_ITER})
            rows = []
            for prm, values in sweep.items():
                for v in values:
                    extra = {"eps": v, "delta": 4 * v} if prm == "eps" else {prm: v}
                    row, _ = run_one("Ours", X, g, K_MAIN, seed, clients, bound, ov_for("Ours", ch, extra))
                    row.update(dataset=ds, param=prm, value=v, rel_error=row.get("sse", np.nan) / base["sse"],
                               base_sse=base["sse"], base_ratio=max_d_ratio(base))
                    rows.append(row)
            append_rows(os.path.join(OUT, f"params_{ds}.csv"), rows)
            rows = []
            for name, (prm, values) in base_sw.items():
                for v in values:
                    row, _ = run_one(name, X, g, K_MAIN, seed, None, bound, ov_for(name, ch, {prm: v}))
                    row.update(dataset=ds, param="lam", value=v, rel_error=row.get("sse", np.nan) / base["sse"],
                               base_sse=base["sse"], base_ratio=max_d_ratio(base))
                    rows.append(row)
            append_rows(os.path.join(OUT, f"sweeps_{ds}.csv"), rows)
            print(f"[params] {ds} seed={seed} done", flush=True)


def cmd_ablation(args):
    ch = choice()
    variants = {"Full": {}, "w/o group penalty": {"lam_g": 0.0}, "w/o individual weight": {"gamma": 0.0},
                "w/o server selection": {"server_select": False}}
    for ds in args.datasets:
        X, g = load_full(ds)
        bound = BOUND.get(ds, "abs")
        for seed in args.seeds or ABL_SEEDS:
            clients = data.dirichlet_partition(g, M, ALPHA_DIRICHLET, seed)
            base, _ = run_one("CDKM", X, g, K_MAIN, seed, None, bound, {"max_iter": MAX_ITER})
            rows = []
            for vname, extra in variants.items():
                row, _ = run_one("Ours", X, g, K_MAIN, seed, clients, bound, ov_for("Ours", ch, extra))
                row.update(dataset=ds, variant=vname, rel_error=row.get("sse", np.nan) / base["sse"],
                           base_ratio=max_d_ratio(base))
                rows.append(row)
            append_rows(os.path.join(OUT, f"ablation_{ds}.csv"), rows)
            print(f"[ablation] {ds} seed={seed} done", flush=True)


def cmd_runtime(args):
    ch = choice()
    out = os.path.join(OUT, f"runtime{args.tag}.csv")
    for ds in args.datasets:
        X, g = load_full(ds)
        bound = BOUND.get(ds, "abs")
        clients = data.dirichlet_partition(g, M, ALPHA_DIRICHLET, 100)
        for name in (args.methods or METHODS):
            row = run_with_timeout(name, X, g, K_MAIN, 100, clients, bound, TIMEOUT, overrides=ov_for(name, ch))
            row["dataset"] = ds
            append_rows(out, [row])
            print(f"[runtime] {ds} n={len(X)} {name:8s} {row['status']} t={row.get('time', float('nan')):.1f}s",
                  flush=True)


def cmd_comm(args):
    """Communication rounds and bytes of a whole run of the two federated algorithms (K = 10, seed 100)."""
    ch = choice()
    out = os.path.join(OUT, "comm_measured.csv")
    for ds in args.datasets:
        X, g = load_full(ds)
        bound = BOUND.get(ds, "abs")
        rows = []
        for m in COMM_M:
            clients = data.dirichlet_partition(g, m, ALPHA_DIRICHLET, 100)
            for name in ["Ours", "F3KM-H"]:
                row, _ = run_one(name, X, g, K_MAIN, 100, clients, bound, ov_for(name, ch))
                row.update(dataset=ds, M=m)
                rows.append(row)
                print(f"[comm] {ds} M={m} {name} rounds={row.get('comm_rounds')} "
                      f"MB={(row.get('comm_up_bytes', 0) + row.get('comm_down_bytes', 0)) / 2**20:.2f}", flush=True)
        append_rows(out, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "pareto", "select", "main", "iter", "params", "ablation", "runtime",
                                    "comm"])
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--sse-cap", type=float, default=1.15)
    ap.add_argument("--grid", default="")
    args = ap.parse_args()
    globals()["cmd_" + args.cmd](args)


if __name__ == "__main__":
    main()
