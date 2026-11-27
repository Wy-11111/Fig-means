"""Shared harness: run one method on one dataset subset and return a flat result row."""
import multiprocessing as mp
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from figmeans import metrics, registry                         # noqa: E402
from figmeans.baselines.common import ResourceLimit            # noqa: E402

from config import DELTA, EPS, MAX_ITER                       # noqa: E402


def method_params(name, bound, overrides=None):
    p = dict(registry.DEFAULTS.get(name, {}))
    p.update({"bound": bound, "eps": EPS, "delta": DELTA, "max_iter": MAX_ITER})
    if overrides:
        p.update(overrides)
    return p


def run_one(name, X, g, k, seed, clients, bound, overrides=None, callback=None):
    params = method_params(name, bound, overrides)
    t0 = time.perf_counter()
    row = {"method": name, "k": k, "seed": seed, "n": len(X)}
    try:
        out = registry.METHODS[name](X, g, k, seed=seed, clients=clients, callback=callback, **params)
    except ResourceLimit as e:
        row.update(status="OOM", error=str(e), time=time.perf_counter() - t0)
        return row, None
    except TimeoutError as e:
        row.update(status="TLE", error=str(e), time=time.perf_counter() - t0)
        return row, None
    except Exception as e:                                    # keep going; record the failure
        row.update(status="ERR", error=f"{type(e).__name__}: {e}", time=time.perf_counter() - t0)
        traceback.print_exc()
        return row, None
    row["time"] = time.perf_counter() - t0
    row["iterations"] = int(out.get("iterations", 1))
    row["time_per_iter"] = row["time"] / max(1, row["iterations"])
    row.update(metrics.all_metrics(X, out["labels"], out["centers"], g, k))
    comm = out.get("comm")
    if comm:
        row.update({f"comm_{key}": v for key, v in comm.items()})
    row["status"] = "OK"
    return row, out


def _worker(q, name, X, g, k, seed, clients, bound, overrides):
    row, _ = run_one(name, X, g, k, seed, clients, bound, overrides)
    q.put(row)


def run_with_timeout(name, X, g, k, seed, clients, bound, timeout, overrides=None):
    """Run in a child process; kill and report TLE after `timeout` seconds."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(q, name, X, g, k, seed, clients, bound, overrides))
    t0 = time.perf_counter()
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.kill()
        p.join()
        return {"method": name, "k": k, "seed": seed, "n": len(X), "status": "TLE",
                "time": time.perf_counter() - t0}
    if p.exitcode != 0 and q.empty():
        return {"method": name, "k": k, "seed": seed, "n": len(X), "status": "OOM",
                "error": f"exit code {p.exitcode}", "time": time.perf_counter() - t0}
    return q.get()


def append_rows(path, rows):
    """Append rows; columns may differ between calls (e.g. 'error' only on failures), so merge
    with the existing file and rewrite it with the union of columns."""
    import pandas as pd
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        df = pd.concat([pd.read_csv(path), df], ignore_index=True, sort=False)
    df.to_csv(path, index=False)


__all__ = ["run_one", "run_with_timeout", "append_rows"]
