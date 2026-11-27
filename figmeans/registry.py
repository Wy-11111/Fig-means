"""Method registry: one name -> one function with a common signature.

fit(X, groups, k, seed=..., clients=..., callback=..., **params) -> dict(labels, centers, ...)

"Ours" is Fig-means: the experiment scripts and the result files use this label, and the figures print it as
Fig-means.
"""
from . import core
from .baselines import cdcs, cdkm, f3km_h, fair_lp, fairkm, fmeans, tkm, vfc

METHODS = {
    "CDKM": cdkm.fit,
    "Fair-LP": fair_lp.fit,
    "FairKM": fairkm.fit,
    "VFC": vfc.fit,
    "F3KM-H": f3km_h.fit,
    "CDCS": cdcs.fit,
    "TKM": tkm.fit,
    "f-means": fmeans.fit,
    "Ours": lambda X, g, k, **kw: core.fit(X, g, k, mode=kw.pop("mode", "parallel"), **kw),
}

ORDER = ["CDKM", "Fair-LP", "FairKM", "VFC", "F3KM-H", "CDCS", "TKM", "f-means", "Ours"]
# algorithms that proceed in rounds (convergence figure)
ITERATIVE = ["CDKM", "FairKM", "VFC", "F3KM-H", "TKM", "f-means", "Ours"]

# Default parameters. The fairness weights of Fig-means (lam_g, gamma), VFC (lam_v) and FairKM (lam_f) are the
# values selected on the validation subsets (results_paper/choice.json). The experiment scripts do not rely on
# them: they read results/choice.json, which `experiments/run.py select` writes.
DEFAULTS = {
    "Ours": {"lam_g": 1000.0, "gamma": 5.0, "tau_q": 0.8, "init_lloyd": 0, "inner_iter": 5,
             "warm": 0, "m_top": 32, "sel_rounds": 3},
    "TKM": {"t": 0.1, "lr": 0.05, "epochs": 5},
    "VFC": {"lam_v": 2.0, "bound_iter": 20},
    "FairKM": {"lam_f": 1e4},
    "f-means": {"eta": 0.7, "theta": 1.0, "n_groups": 10},
    "F3KM-H": {"rho0": 0.1, "nb": 32},
    "CDCS": {"dilation": 3.0, "swaps": 300, "coreset_frac": 0.1},
}
