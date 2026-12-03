"""Builds the PDF panels of Figures 4-5 from results/ (run_paper_experiments.py) and the rows of Table 3.

Each panel has the same canvas size and axes placement as the corresponding PNG panel in the paper,
so it can replace it one-to-one in the LaTeX source.
"""
import glob, os, pickle
import numpy as np, scipy.stats
import matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.style.use("default")
plt.rcParams.update({"font.family": "DejaVu Sans",   # as in the original figures
                     "pdf.fonttype": 42})            # embed TrueType fonts (no Type 3)
OUT     = "figures_paper"
METHODS = ["DR", "IPW", "X", "Naive", "Exact", "Inexact"]
ALPHAS  = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]

# (canvas size in inches, axes rectangle in figure coordinates) measured from the panels in the paper
GEOM = {
    "hetero_zeta_1_DR_stoch_dom_NeurIPS": ((1.6305, 1.1761), [0.2238, 0.2557, 0.7131, 0.6545]),
    "hetero_zeta_1_IPW_stoch_dom_NeurIPS": ((1.3659, 1.1708), [0.0734, 0.2568, 0.8513, 0.6575]),
    "hetero_zeta_1_X_stoch_dom_NeurIPS": ((1.3659, 1.1708), [0.0734, 0.2568, 0.8513, 0.6575]),
    "hetero_zeta_0_DR_stoch_dom_NeurIPS": ((1.6305, 1.1761), [0.2238, 0.2557, 0.7131, 0.6545]),
    "hetero_zeta_0_IPW_stoch_dom_NeurIPS": ((1.4434, 1.1708), [0.1231, 0.2568, 0.8056, 0.6575]),
    "hetero_zeta_0_X_stoch_dom_NeurIPS": ((1.3659, 1.1708), [0.0734, 0.2568, 0.8513, 0.6575]),
    "zeta_1_coverage": ((1.8227, 1.3877), [0.1999, 0.0952, 0.7438, 0.8327]),
    "zeta_1_width": ((1.788, 1.3717), [0.1843, 0.0846, 0.7582, 0.8424]),
    "zeta_1_pehe": ((1.8227, 1.3583), [0.1999, 0.0756, 0.7438, 0.8507]),
    "zeta_0_coverage": ((1.9054, 1.5558), [0.1912, 0.193, 0.7115, 0.7427]),
    "zeta_0_width": ((1.8707, 1.5558), [0.1762, 0.193, 0.7247, 0.7427]),
    "zeta_0_pehe": ((1.9054, 1.5558), [0.1912, 0.193, 0.7115, 0.7427]),
    "ihdp_DR_stoch_dom_NeurIPS": ((1.6305, 1.1735), [0.2238, 0.2563, 0.7131, 0.656]),
    "ihdp_IPW_stoch_dom_NeurIPS": ((1.4765, 1.1694), [0.142, 0.2568, 0.7884, 0.6575]),
    "ihdp_X_stoch_dom_NeurIPS": ((1.4434, 1.1708), [0.1231, 0.2568, 0.8056, 0.6575]),
    "nlsm_DR_stoch_dom_NeurIPS": ((1.6305, 1.1761), [0.2238, 0.2557, 0.7131, 0.6545]),
    "nlsm_IPW_stoch_dom_NeurIPS": ((1.3659, 1.1708), [0.0734, 0.2568, 0.8513, 0.6575]),
    "nlsm_X_stoch_dom_NeurIPS": ((1.4765, 1.1694), [0.1203, 0.2568, 0.7884, 0.6575]),
}

# x-axis ranges of the CDF panels (covering ~1st-99th percentiles of the conformity scores)
XLIMS = {"zeta_1": {"DR": (-4, 4), "IPW": (-7, 4), "X": (-2, 3)},
         "zeta_0": {"DR": (-4, 4), "IPW": (-5, 4), "X": (-3, 3)},
         "ihdp":   {"DR": (-5, 7), "IPW": (-15, 15), "X": (-2, 3)},
         "nlsm":   {"DR": (-4, 4), "IPW": (-5, 5), "X": (-1, 1)}}

# axes rectangles (figure coordinates) of the three box-plot panels, measured from the paper's Figure 4(b)
BOX_AXES = {"hetero_zeta_1_box_plots_NeurIPS": [[0.0369, 0.1169, 0.2850, 0.8329], [0.3590, 0.1169, 0.2850, 0.8329], [0.6811, 0.1169, 0.2846, 0.8329]],
            "hetero_zeta_0_box_plots_NeurIPS": [[0.0369, 0.1169, 0.2901, 0.8329], [0.3616, 0.1169, 0.2897, 0.8329], [0.6858, 0.1169, 0.2897, 0.8329]]}

PLOT_PARAMS = [dict(color="b", marker="o", markeredgecolor="white", markersize=5, markeredgewidth=1, linestyle="--"),
               dict(color="r", marker="v", markeredgecolor="white", markersize=6, markeredgewidth=1, linestyle="--"),
               dict(color="g", marker="+", markersize=5, alpha=.7),
               dict(color="purple", marker="o", markeredgecolor="white", markersize=5, markeredgewidth=1, linestyle="--"),
               dict(color="lightcoral", marker="o", markeredgecolor="white", markersize=5, markeredgewidth=1, linestyle="--"),
               dict(color="orange", marker="s", markeredgecolor="white", markersize=5, markeredgewidth=1, linestyle="--")]


def load(job):
    """Merge the result chunks of one job: {method: [runs]} or {alpha: {method: [runs]}}."""
    out = {}
    for f in sorted(glob.glob(f"results/{job}_*.pkl"), key=lambda f: (f.split("_")[-3], int(f.split("_")[-2]))):
        res = pickle.load(open(f, "rb"))
        for k, v in res.items():
            if isinstance(v, dict):
                for m, runs in v.items():
                    out.setdefault(k, {}).setdefault(m, []).extend(runs)
            elif isinstance(v, list):
                out.setdefault(k, []).extend(v)
            else:
                out[k] = v
    return out


def panel(name):
    fig = plt.figure(figsize=GEOM[name][0])
    return fig, fig.add_axes(GEOM[name][1])


def cdf_panel(name, runs, xlim, band="minmax"):
    """Average empirical CDFs of meta-learner (blue) and oracle (red) conformity scores over runs."""
    x  = np.linspace(xlim[0], xlim[1], 500)
    fig, ax = panel(name)
    for k, color in [(0, "b"), (1, "r")]:
        C = np.array([(r[3][k].reshape((-1, 1)) < x).mean(0) for r in runs])
        m = C.mean(0)
        if band == "minmax":
            lo, hi = C.min(0), C.max(0)
        else:
            h = scipy.stats.sem(C, axis=0) * scipy.stats.t.ppf(0.975, len(C) - 1)
            lo, hi = m - h, m + h
        ax.plot(x, m, color=color)
        ax.fill_between(x, lo, hi, alpha=0.1, color=color)
    ax.set_xlim(*xlim)
    ax.set_yticks([0, 0.5, 1] if "_DR_" in name else [])
    ax.tick_params(axis="both", which="major", labelsize=7.5)
    fig.savefig(f"{OUT}/{name}.pdf")
    plt.close(fig)


def box_plots(name, res, oracle_width, ticks, alpha=0.1):
    data = [[[r[j] for r in res[m]] for m in METHODS] for j in range(3)]
    fig  = plt.figure(figsize=(6.25, 3))
    axes = [fig.add_axes(rect) for rect in BOX_AXES[name]]
    for ax, d, title in zip(axes, data, ["Coverage", "Average Length", "PEHE"]):
        ax.boxplot(d, boxprops=dict(linestyle='-', linewidth=1, color="black", facecolor='lightyellow'),
                   medianprops=dict(linestyle='-', linewidth=.9, color='red'),
                   meanprops=dict(marker='o', markersize=4.5, markeredgecolor='black', markerfacecolor='white'),
                   showmeans=True, meanline=False, showcaps=True, showbox=True, showfliers=True, notch=False,
                   patch_artist=True, widths=0.5, vert=False,
                   flierprops={'marker': 'o', 'markersize': 2, 'markerfacecolor': 'black', 'color': 'lightgray'})
        ax.set_xticks(ticks[title])
        ax.tick_params(axis='both', which='major', labelsize=7.5)
        if title == "Coverage":
            ax.set_xlim(0, 1.1)
            ax.axvline(x=1 - alpha, color='red', linewidth=3, alpha=0.25)
        elif title == "Average Length":
            ax.axvline(x=oracle_width, color='blue', linewidth=3, alpha=0.25)
        ax.set_yticks([])
    fig.savefig(f"{OUT}/{name}.pdf", transparent=True)
    plt.close(fig)


def sweep_panel(name, res, metric, xticks):
    j = {"Coverage": 0, "Width": 1, "PEHE": 2}[metric]
    fig, ax = panel(name)
    for m, params in zip(METHODS, PLOT_PARAMS):
        ax.plot(1 - np.array(ALPHAS), [np.mean([r[j] for r in res[a][m]]) for a in ALPHAS], **params)
    if metric == "Coverage":
        ax.plot(1 - np.array(ALPHAS), 1 - np.array(ALPHAS), linestyle="--", linewidth=2, color="black")
        ax.set_yticks([0, 0.5, 1])
    elif metric == "PEHE":    # one-decimal ticks, so the labels fit the panel's original label space
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.set_xticks([0, 0.5, 1] if xticks else [])
    ax.tick_params(axis='both', which='major', labelsize=7.5)
    fig.savefig(f"{OUT}/{name}.pdf", transparent=True)   # panels overlap in the composite figure
    plt.close(fig)


def table3_rows(ihdp, nlsm):
    def cell(v, gray=False, bold=False):
        fmt = lambda x: f"{x:.2f}" if abs(x) < 10 else (f"{x:.1f}" if abs(x) < 100 else f"{x:.0f}")
        s = f"{fmt(np.mean(v))} ({fmt(scipy.stats.sem(v) * scipy.stats.t.ppf(0.975, len(v) - 1))})"
        return r"\textcolor{gray}{" + s + "}" if gray else (r"\textbf{" + s + "}" if bold else s)
    stats = {}
    for ds, res in [("IHDP", ihdp), ("NLSM", nlsm)]:
        cov   = {m: np.mean([r[0] for r in res[m]]) for m in METHODS}
        valid = [m for m in METHODS if cov[m] >= 0.895]
        best_len  = min(valid, key=lambda m: np.mean([r[1] for r in res[m]]))
        best_rmse = min(METHODS, key=lambda m: np.mean([r[2] for r in res[m]]))
        stats[ds] = {m: [cell([r[0] for r in res[m]], gray=m not in valid),
                         cell([r[1] for r in res[m]], bold=m == best_len),
                         cell([r[2] for r in res[m]], bold=m == best_rmse)] for m in METHODS}
    names = {"Naive": r"Na\"{i}ve", "Exact": "Exact", "Inexact": "Inexact", "X": "X", "IPW": "IPW", "DR": "DR"}
    rows  = [names[m] + " & " + " & ".join(stats["IHDP"][m] + stats["NLSM"][m]) + r" \\"
             for m in ["Naive", "Exact", "Inexact", "X", "IPW", "DR"]]
    return "\n".join(rows[:3] + [r"\midrule"] + rows[3:]) + "\n"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    # Figure 4(a)-(b): Setup A (zeta_1, gamma=1) and Setup B (zeta_0, gamma=0)
    for job, tag in [("A", "zeta_1"), ("B", "zeta_0")]:
        res = load(job)
        for m in ["DR", "IPW", "X"]:
            cdf_panel(f"hetero_{tag}_{m}_stoch_dom_NeurIPS", res[m], XLIMS[tag][m])
        rmse = np.concatenate([[r[2] for r in res[m]] for m in METHODS])
        box_plots(f"hetero_{tag}_box_plots_NeurIPS", res, res["oracle_width"],
                  {"Coverage": [0, 0.5, 1], "Average Length": [0, 5, 10, 15],
                   "PEHE": [0, 0.5, 1] if rmse.max() < 1.05 else np.arange(0.5, rmse.max() + 0.25, 0.5)})

    # Figure 4(c): coverage sweeps (Setup A without x tick labels, as in the paper)
    for job, tag, xticks in [("sweepA", "zeta_1", False), ("sweepB", "zeta_0", True)]:
        res = load(job)
        for metric, suffix in [("Coverage", "coverage"), ("Width", "width"), ("PEHE", "pehe")]:
            sweep_panel(f"{tag}_{suffix}", res, metric, xticks)

    # Figure 5 and Table 3: IHDP / NLSM
    ihdp, nlsm = load("IHDP"), load("NLSM")
    for ds, res in [("ihdp", ihdp), ("nlsm", nlsm)]:
        for m in ["DR", "IPW", "X"]:
            cdf_panel(f"{ds}_{m}_stoch_dom_NeurIPS", res[m], XLIMS[ds][m], band="ci")
    open(f"{OUT}/table3_rows.tex", "w").write(table3_rows(ihdp, nlsm))
