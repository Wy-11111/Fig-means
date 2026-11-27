"""Figures of the experiments, drawn from the merged result files.

    python plots/paper_figs.py --results results_paper/merged --out figures     # the figures of the paper
    python plots/paper_figs.py                                                  # from results/merged

All three metrics are drawn as they are, and lower is better for all of them: the largest proportion gap, the
maximum-to-average distance ratio max_d / sqrt(SSE / N), and the SSE divided by that of CDKM. The bars of the ratio
and of the SSE start at a round value below the smallest bar (the ticks give the true values). The curves pass
through every measured point (monotone cubic interpolation). The numbers behind the figures are also written to
<out>/fig_numbers.txt.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "merged")      # set by main()
FIG = os.path.join(ROOT, "figures")
NOTES = []

W = 5.46
FT, FL, FK, FG = 7.8, 7.4, 6.8, 7.0
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": FL, "axes.titlesize": FT, "axes.labelsize": FL,
    "xtick.labelsize": FK, "ytick.labelsize": FK, "legend.fontsize": FG,
    "axes.linewidth": 0.5, "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
    "hatch.linewidth": 0.3, "grid.color": "#D6D6D6", "grid.linestyle": (0, (3, 2)), "grid.linewidth": 0.35,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.minor.size": 1.1, "ytick.minor.size": 1.1,
    "xtick.major.pad": 1.4, "ytick.major.pad": 1.2, "axes.titlepad": 2.4, "axes.labelpad": 1.4,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})

DATASETS = ["Bank", "Census", "Creditcard", "Diabetes"]
REL = {"Bank"}
EPS = 0.05
ORDER = ["CDKM", "Fair-LP", "FairKM", "VFC", "F3KM-H", "CDCS", "TKM", "f-means", "Ours"]   # ours last
ITERATIVE = ["CDKM", "FairKM", "VFC", "F3KM-H", "TKM", "f-means", "Ours"]
LAB = {n: n for n in ORDER}
LAB["Ours"] = "Fig-means"
#           line colour, marker, bar fill, hatch
STY = {
    "CDKM":    ("#6E6E6E", "s", "#E3E3E3", ""),
    "Fair-LP": ("#7B5EA7", "P", "#D9CCEB", "///"),
    "FairKM":  ("#3B6FB6", "D", "#BCD2EF", "\\\\\\"),
    "VFC":     ("#24959A", "h", "#B5E1E2", "..."),
    "F3KM-H":  ("#4E9A4F", "v", "#C6E5C3", "---"),
    "CDCS":    ("#C9A000", "o", "#F6E7A1", "|||"),
    "TKM":     ("#E07A2B", "X", "#F9CFAE", "++"),
    "f-means": ("#8C5A3C", "^", "#DFC9B8", "oo"),
    "Ours":    ("#D62728", "*", "#F08A8A", "xxx"),
}
EDGE = "#333333"
EDGE_LW = 0.3
GAP, RATIO, SSE = "Max. prop. gap", "Distance ratio", "SSE"
LEFT, RIGHT = 0.52, 0.05
BAR_W = 0.62


def lw(n):
    return 1.1 if n == "Ours" else 0.75


def ms(n):
    return 4.6 if n == "Ours" else 2.9


def z(n):
    return 6 if n == "Ours" else 3


# ---------------------------------------------------------------- layout
def new_fig(H):
    return plt.figure(figsize=(W, H))


def axes_grid(fig, H, top, nrow, ncol, row_h, hgap=0.10, wgap=0.30, left=LEFT, right=RIGHT):
    pw = (W - left - right - (ncol - 1) * wgap) / ncol
    axes = np.empty((nrow, ncol), dtype=object)
    for r in range(nrow):
        y = H - top - (r + 1) * row_h - r * hgap
        for c in range(ncol):
            ax = fig.add_axes([(left + c * (pw + wgap)) / W, y / H, pw / W, row_h / H])
            ax.yaxis.grid(True, which="major", zorder=0)
            ax.set_axisbelow(True)
            axes[r, c] = ax
    return axes


def legend(fig, H, handles, labels, ncol, y_in=0.02, left=LEFT, right=RIGHT, hl=2.0, columnspacing=1.0, **kw):
    x = (left + W - right) / 2 / W
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(x, 1 - y_in / H), ncol=ncol, frameon=False,
               handlelength=hl, handletextpad=0.4, columnspacing=columnspacing, borderaxespad=0, **kw)


def xlabel(fig, H, text, left=LEFT, right=RIGHT, y_in=0.02):
    fig.text((left + W - right) / 2 / W, y_in / H, text, ha="center", va="bottom", fontsize=FL)


def bar_patch(n):
    _, _, f, h = STY[n]
    return Patch(facecolor=f, edgecolor=EDGE, hatch=h, lw=EDGE_LW)


def line_handle(n):
    c, mk, _, _ = STY[n]
    return Line2D([], [], color=c, marker=mk, ls="-", lw=lw(n), ms=ms(n), mec=c, mfc="white", mew=0.7)


def dot_handle(n):
    c, mk, _, _ = STY[n]
    return Line2D([], [], color=c, marker=mk, ls="none", ms=ms(n), mec=c, mfc=c if n == "Ours" else "white",
                  mew=0.7)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    fig.savefig(os.path.join(FIG, name.replace(".pdf", ".png")), dpi=250)
    plt.close(fig)
    print("wrote", name)


def eps_line(ax, ds):
    if ds not in REL:
        ax.axhline(EPS, color="#404040", lw=0.55, ls=(0, (3, 2)), zorder=2)


def ref_line(ax, y=1.0):
    ax.axhline(y, color="#404040", lw=0.5, ls=(0, (3, 2)), zorder=2)


# ---------------------------------------------------------------- bars that all point upward
def bar_floor(values, start_at_zero=False):
    """Bottom of the y-axis: 0 for the gap; otherwise a round tick below the smallest value, so every bar points
    upward and the differences stay visible (the tick labels give the true values)."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if start_at_zero or len(v) == 0:
        return 0.0
    target = 0.8 * v.min()                       # same rule everywhere: about 80% of the smallest bar,
    if target <= 0:                              # rounded down to a half step of its leading digit
        return 0.0
    half = 10 ** np.floor(np.log10(target)) / 2
    return float(np.floor(target / half + 1e-9) * half)


def draw_bars(ax, vals, names, styles, start_at_zero=False, width=BAR_W):
    """vals: list of values (nan = no bar); styles: list of (fill, hatch, edge lw, zorder)."""
    floor = bar_floor(vals, start_at_zero)
    top = np.nanmax(vals)
    for i, (v, (f, h, elw, zz)) in enumerate(zip(vals, styles)):
        if np.isfinite(v):
            ax.bar(i, v - floor, bottom=floor, width=width, color=f, edgecolor=EDGE, hatch=h, lw=elw, zorder=zz)
    ax.set_ylim(floor, top + 0.08 * (top - floor))
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(vals) - 0.4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))


def method_styles(names):
    return [(STY[n][2], STY[n][3], EDGE_LW, z(n)) for n in names]


# ---------------------------------------------------------------- smooth curves through the measured points
def smooth_plot(ax, x, y, n, every=None):
    c, mk, _, _ = STY[n]
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) >= 3:
        xs = np.linspace(x.min(), x.max(), 200)
        ax.plot(xs, PchipInterpolator(x, y)(xs), color=c, lw=lw(n), zorder=z(n), solid_capstyle="round")
    else:
        ax.plot(x, y, color=c, lw=lw(n), zorder=z(n))
    idx = range(len(x)) if every is None else [i for i in every if i < len(x)]
    ax.plot(x[list(idx)], y[list(idx)], ls="none", marker=mk, ms=ms(n), mec=c, mfc="white", mew=0.7,
            zorder=z(n) + 0.5)


def auto_top(curves, factor=1.35):
    peaks = sorted((s.max() for s in curves.values()), reverse=True)
    if len(peaks) >= 2:
        base = min(s.min() for s in curves.values())
        if peaks[0] - base > 2.5 * max(peaks[1] - base, 1e-9):
            return base + factor * (peaks[1] - base)
    return None


def draw_lines(ax, d, methods, every=None):
    curves = {n: d.loc[n] for n in methods if n in d.index.get_level_values(0)}
    top = auto_top(curves)
    cut = []
    for n, s in curves.items():
        smooth_plot(ax, s.index.values, s.values, n, every)
        if top is not None and s.max() > top:
            cut.append(f"{LAB[n]} up to {s.max():.2f}")
    if top is not None:
        low = min(s.min() for s in curves.values())
        ax.set_ylim(low - 0.06 * (top - low), top)
        if cut:
            ax.text(0.97, 0.95, "; ".join(cut), transform=ax.transAxes, ha="right", va="top", fontsize=FK - 0.6,
                    color="#404040")


# ---------------------------------------------------------------- data
def load_main():
    m = pd.read_csv(os.path.join(RES, "main.csv"))
    m = m[(m.status == "OK") & (m.n_clusters_used == m.k)].copy()
    key = list(zip(m.dataset, m.seed, m.k))
    ref = m[m.method == "CDKM"].set_index(["dataset", "seed", "k"])
    m["ratio"] = m.max_d / np.sqrt(m.sse / m.n)
    m["sse_rel"] = m.sse.values / ref.sse.loc[key].values
    return m


def load_iter():
    it = pd.read_csv(os.path.join(RES, "iter.csv"))
    final = it[it.method == "CDKM"].sort_values("iter").groupby(["dataset", "seed"]).sse.last()
    it["sse_rel"] = it.sse.values / final.loc[list(zip(it.dataset, it.seed))].values
    return it


ROWS = [("prop_gap", GAP), ("ratio", RATIO), ("sse_rel", SSE)]


# ---------------------------------------------------------------- figure: comparison at K = 10
def fig_k10(m):
    row_h, hgap, top, bottom = 0.80, 0.10, 0.52, 0.04
    H = top + 3 * row_h + 2 * hgap + bottom
    fig = new_fig(H)
    left = 0.56
    axes = axes_grid(fig, H, top, 3, 4, row_h, hgap=hgap, wgap=0.30, left=left)
    legend(fig, H, [bar_patch(n) for n in ORDER], [LAB[n] for n in ORDER], ncol=5, left=left, hl=1.5)
    k10 = m[m.k == 10].groupby(["dataset", "method"])[[c for c, _ in ROWS]].mean()
    for r, (col, lab) in enumerate(ROWS):
        for j, ds in enumerate(DATASETS):
            ax = axes[r, j]
            vals = [k10.loc[(ds, n), col] if (ds, n) in k10.index else np.nan for n in ORDER]
            draw_bars(ax, vals, ORDER, method_styles(ORDER), start_at_zero=(col == "prop_gap"))
            if col == "prop_gap":
                eps_line(ax, ds)
            if r == 0:
                ax.set_title(ds)
        axes[r, 0].set_ylabel(lab)
    save(fig, "fig_k10.pdf")


# ---------------------------------------------------------------- figure: effect of K
def fig_vary_k(m):
    row_h, hgap, top, bottom = 0.80, 0.10, 0.52, 0.32
    H = top + 3 * row_h + 2 * hgap + bottom
    fig = new_fig(H)
    left = 0.56
    axes = axes_grid(fig, H, top, 3, 4, row_h, hgap=hgap, wgap=0.30, left=left)
    legend(fig, H, [line_handle(n) for n in ORDER], [LAB[n] for n in ORDER], ncol=5, left=left, hl=1.8)
    for r, (col, lab) in enumerate(ROWS):
        for j, ds in enumerate(DATASETS):
            ax = axes[r, j]
            d = m[m.dataset == ds].groupby(["method", "k"])[col].mean()
            draw_lines(ax, d, ORDER)
            if col == "prop_gap":
                eps_line(ax, ds)
            ax.set_xticks(range(3, 11))
            ax.set_xlim(2.7, 10.3)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            if r < 2:
                ax.tick_params(labelbottom=False)
            if r == 0:
                ax.set_title(ds)
        axes[r, 0].set_ylabel(lab)
    xlabel(fig, H, "Number of clusters $K$", left=left)
    save(fig, "fig_vary_k.pdf")


# ---------------------------------------------------------------- figure: both kinds of fairness at K = 10
def fig_plane(m):
    row_h, top, bottom = 1.10, 0.40, 0.32
    H = top + row_h + bottom
    fig = new_fig(H)
    axes = axes_grid(fig, H, top, 1, 4, row_h, wgap=0.30)
    legend(fig, H, [dot_handle(n) for n in ORDER], [LAB[n] for n in ORDER], ncol=9, hl=1.0, columnspacing=0.7)
    k10 = m[m.k == 10].groupby(["dataset", "method"])[["ratio", "prop_gap"]].mean()
    for j, ds in enumerate(DATASETS):
        ax = axes[0, j]
        for n in ORDER:
            if (ds, n) not in k10.index:
                continue
            c, mk, _, _ = STY[n]
            v = k10.loc[(ds, n)]
            ax.plot(v.ratio, v.prop_gap, ls="none", marker=mk, ms=ms(n) + (0.8 if n == "Ours" else 0.5), mec=c,
                    mfc=c if n == "Ours" else "white", mew=0.75, zorder=z(n))
        eps_line(ax, ds)
        ax.xaxis.grid(True, which="major", zorder=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.set_title(ds)
    axes[0, 0].set_ylabel(GAP)
    xlabel(fig, H, RATIO)
    save(fig, "fig_fairness_plane.pdf")


# ---------------------------------------------------------------- efficiency
def fig_conv(it):
    row_h, top, bottom = 1.00, 0.40, 0.32
    H = top + row_h + bottom
    fig = new_fig(H)
    axes = axes_grid(fig, H, top, 1, 4, row_h, wgap=0.30)
    legend(fig, H, [line_handle(n) for n in ITERATIVE], [LAB[n] for n in ITERATIVE], ncol=7, hl=1.8,
           columnspacing=0.8)
    for j, ds in enumerate(DATASETS):
        ax = axes[0, j]
        d = it[it.dataset == ds].groupby(["method", "iter"]).sse_rel.mean()
        draw_lines(ax, d, ITERATIVE, every=[0, 2, 4, 9, 14, 19])
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.set_title(ds)
    axes[0, 0].set_ylabel(SSE)
    xlabel(fig, H, "Round")
    save(fig, "fig_eff_conv.pdf")


def fig_runtime():
    r = pd.read_csv(os.path.join(RES, "runtime.csv"))
    sets = [ds for ds in DATASETS + ["Census1990"] if ds in set(r.dataset)]
    g = r.groupby(["dataset", "method"]).agg(time=("time", "mean"), status=("status", "first"))
    ok = g[g.status == "OK"].time
    lo = 10 ** np.floor(np.log10(ok.min()))
    hi = 10 ** np.ceil(np.log10(ok.max()))
    row_h, top, bottom = 0.78, 0.38, 0.04
    H = top + row_h + bottom
    fig = new_fig(H)
    axes = axes_grid(fig, H, top, 1, len(sets), row_h, wgap=0.10)
    legend(fig, H, [bar_patch(n) for n in ORDER], [LAB[n] for n in ORDER], ncol=9, hl=1.3, columnspacing=0.6)
    for j, ds in enumerate(sets):
        ax = axes[0, j]
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        for i, n in enumerate(ORDER):
            if (ds, n) not in g.index:
                continue
            t, st = g.loc[(ds, n)]
            _, _, f, h = STY[n]
            if st == "OK":
                ax.bar(i, t - lo, bottom=lo, width=BAR_W, color=f, edgecolor=EDGE, hatch=h, lw=EDGE_LW, zorder=z(n))
            else:
                ax.text(i, lo * 1.4, st, rotation=90, ha="center", va="bottom", fontsize=FK - 1.0, color="#404040")
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_yticks([t for t in [1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3] if lo <= t <= hi])
        ax.set_xticks([])
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
        ax.set_title(ds)
        if j:
            ax.tick_params(labelleft=False)
    axes[0, 0].set_ylabel("Time (s)")
    save(fig, "fig_eff_time.pdf")


# ---------------------------------------------------------------- ablation
VARIANTS = [("w/o group penalty", "w/o group term", "#D9CCEB", "///"),
            ("w/o individual weight", "w/o distance weight", "#BCD2EF", "\\\\\\"),
            ("w/o server selection", "w/o verification", "#C6E5C3", "---"),
            ("Full", "Fig-means (full)", STY["Ours"][2], STY["Ours"][3])]


def fig_variants():
    a = pd.read_csv(os.path.join(RES, "ablation.csv"))
    a = a[a.status == "OK"].copy()
    a["ratio"] = a.max_d / np.sqrt(a.sse / a.n)
    a["sse_rel"] = a.rel_error
    g = a.groupby(["dataset", "variant"])[["prop_gap", "ratio", "sse_rel"]].mean()
    row_h, hgap, top, bottom = 0.80, 0.08, 0.36, 0.04
    H = top + 3 * row_h + 2 * hgap + bottom
    fig = new_fig(H)
    left = 0.56
    axes = axes_grid(fig, H, top, 3, 4, row_h, hgap=hgap, wgap=0.30, left=left)
    legend(fig, H, [Patch(facecolor=f, edgecolor=EDGE, hatch=h, lw=EDGE_LW) for _, _, f, h in VARIANTS],
           [lab for _, lab, _, _ in VARIANTS], ncol=4, left=left, hl=1.5)
    styles = [(f, h, EDGE_LW, 6 if v == "Full" else 3) for v, _, f, h in VARIANTS]
    for r, (col, lab) in enumerate(ROWS):
        for j, ds in enumerate(DATASETS):
            ax = axes[r, j]
            vals = [g.loc[(ds, v), col] if (ds, v) in g.index else np.nan for v, _, _, _ in VARIANTS]
            draw_bars(ax, vals, [v for v, _, _, _ in VARIANTS], styles, start_at_zero=(col == "prop_gap"),
                      width=0.55)
            if col == "prop_gap":
                eps_line(ax, ds)
            if r == 0:
                ax.set_title(ds)
        axes[r, 0].set_ylabel(lab)
    for (ds, v), row in g.iterrows():
        NOTES.append(f"ablation {ds} {v}: gap {row.prop_gap:.3f} ratio {row.ratio:.3f} sse_rel {row.sse_rel:.3f}")
    save(fig, "fig_abl_variants.pdf")


# ---------------------------------------------------------------- parameter sensitivity
PCOL = ["#3B6FB6", "#E8A13A", "#2E8B57", "#8E44AD", "#36A9E1", "#8C5A3C"]


def _light(hexc, t=0.45):
    rgb = np.array([int(hexc[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return tuple(rgb + (1 - rgb) * t)


def fig_params():
    with open(os.path.join(RES, "choice.json")) as f:
        ch = json.load(f)["Ours"]
    default = {"lam_g": ch["lam_g"], "gamma": ch["gamma"], "eps": EPS}
    p = pd.read_csv(os.path.join(RES, "params.csv"))
    p = p[p.status == "OK"].copy()
    p["ratio"] = p.max_d / np.sqrt(p.sse / p.n)
    p["sse_rel"] = p.rel_error
    blocks = [("lam_g", r"$\lambda_G$", [("prop_gap", GAP), ("sse_rel", SSE)]),
              ("gamma", r"$\gamma$", [("ratio", RATIO), ("sse_rel", SSE)]),
              ("eps", r"$\varepsilon$", [("prop_gap", GAP), ("sse_rel", SSE)])]
    row_h, hgap, leg_h, bgap, title_h, bottom = 0.72, 0.07, 0.22, 0.10, 0.18, 0.04
    blk_h = leg_h + 2 * row_h + hgap
    H = title_h + 3 * blk_h + 2 * bgap + bottom
    fig = new_fig(H)
    left = 0.56
    y = 0.0
    for b, (prm, sym, rows) in enumerate(blocks):
        q = p[p.param == prm]
        g = q.groupby(["dataset", "value"])[["prop_gap", "ratio", "sse_rel"]].mean()
        values = sorted(q.value.unique())
        cols = PCOL[:len(values)]
        top = y + leg_h + (title_h if b == 0 else 0)
        hs = [Patch(facecolor=_light(c), edgecolor=EDGE, lw=0.9 if v == default[prm] else EDGE_LW)
              for v, c in zip(values, cols)]
        labs = [f"{sym} = {v:g}" + (" (default)" if v == default[prm] else "") for v in values]
        legend(fig, H, hs, labs, ncol=len(values), y_in=y + 0.02, left=left, hl=1.3, columnspacing=0.8)
        axes = axes_grid(fig, H, top, 2, 4, row_h, hgap=hgap, wgap=0.30, left=left)
        styles = [(_light(c), "", 0.9 if v == default[prm] else EDGE_LW, 4 if v == default[prm] else 3)
                  for v, c in zip(values, cols)]
        for r, (col, lab) in enumerate(rows):
            for j, ds in enumerate(DATASETS):
                ax = axes[r, j]
                vals = [g.loc[(ds, v), col] if (ds, v) in g.index else np.nan for v in values]
                draw_bars(ax, vals, values, styles, start_at_zero=(col == "prop_gap"), width=0.62)
                if col == "prop_gap":
                    eps_line(ax, ds)
                if b == 0 and r == 0:
                    ax.set_title(ds)
            axes[r, 0].set_ylabel(lab)
        y = top + 2 * row_h + hgap + bgap
        for v in values:
            NOTES.append(f"param {prm}={v:g}: " + ", ".join(
                f"{ds} gap {g.loc[(ds, v), 'prop_gap']:.3f} ratio {g.loc[(ds, v), 'ratio']:.3f} "
                f"sse_rel {g.loc[(ds, v), 'sse_rel']:.3f}" for ds in DATASETS if (ds, v) in g.index))
    save(fig, "fig_abl_params.pdf")


def notes(m):
    for col in ["prop_gap", "ratio", "sse_rel"]:
        NOTES.append(f"== {col} at K = 10\n" + m[m.k == 10].groupby(["dataset", "method"])[col].mean()
                     .unstack(0).round(3).to_string())
        NOTES.append(f"== {col} averaged over datasets, by K\n" + m.groupby(["method", "k"])[col].mean()
                     .unstack().round(3).to_string())


def main():
    global RES, FIG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=RES, help="folder with the merged result files")
    ap.add_argument("--out", default=FIG, help="folder for the figures")
    args = ap.parse_args()
    RES, FIG = args.results, args.out
    os.makedirs(FIG, exist_ok=True)
    m = load_main()
    notes(m)
    fig_k10(m)
    fig_vary_k(m)
    fig_plane(m)
    fig_conv(load_iter())
    fig_runtime()
    fig_variants()
    fig_params()
    with open(os.path.join(FIG, "fig_numbers.txt"), "w") as f:
        f.write("\n".join(NOTES) + "\n")


if __name__ == "__main__":
    main()
