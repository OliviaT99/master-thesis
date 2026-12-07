"""Thesis figures for the simulation study, drawn from results/simulation/tables/.

    python -m thesis.simulation.figures      # after `python -m thesis.simulation.analyse`

Writes PDF (thesis) and PNG (slides) to results/figures/:
  fig_gamma_curves     value gain over Arm 2 vs gamma, budget PT-CATE (hard deployment)
  fig_hard_vs_smooth   hard - smooth deployment gap by cost structure and arm
  fig_gain_by_cost     Arm 3 - Arm 2 by cost structure (hard deployment)
All values: true policy value per 1,000 eligible customers; whiskers/bands = 95%
t-intervals over 20 replicates. Colours: validated categorical palette (dataviz skill,
slots 1-4, colour-blind checked); identity is also carried by labels or marker shapes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # categorical slots 1-4 (light)
TEXT, TEXT2, GRID, ZERO = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
MARKERS = ["o", "s", "D"]
T975 = stats.t.ppf(0.975, 19)                                 # 20 replicates

CELL_LABELS = {(0.0, "none"): "ρ = 0", (0.5, "other"): "ρ = 0.5, unrelated",
               (0.5, "cutoff"): "ρ = 0.5, at cutoff", (0.8, "other"): "ρ = 0.8, unrelated"}
COST_LABELS = {"effect_pos": "Correlated with effect (+)", "homogeneous": "Homogeneous",
               "tiers": "Three tiers", "basket": "Basket-proportional",
               "effect_neg": "Correlated with effect (−)"}
CLASS_LABELS = {"linear": "Linear score (35 parameters)", "segment": "Segment score (9 cells)"}


def style():
    plt.rcParams.update({
        "font.family": ["Inter", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9.5,
        "axes.titleweight": "bold", "axes.labelsize": 9, "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 8.5, "figure.dpi": 150, "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def zero_line(ax, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(0, color=ZERO, lw=0.9, zorder=1)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_gamma_curves(curves: pd.DataFrame, out: Path):
    d = curves[(curves.family == "Budget PT-CATE (Arm 3/3b)") & (curves.deploy == "hard")].copy()
    gammas = sorted(d.gamma.unique())
    pos = {g: i for i, g in enumerate(gammas)}                 # categorical spacing: grid is uneven
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey=True)
    for r, klass in enumerate(("linear", "segment")):
        for c, n in enumerate((20000, 100000)):
            ax = axes[r, c]
            zero_line(ax)
            panel = d[(d.klass == klass) & (d.n_train == n)]
            for i, (key, lab) in enumerate(CELL_LABELS.items()):
                s = panel[(panel.rho == key[0]) & (panel.kind == key[1])].sort_values("gamma")
                x = s.gamma.map(pos).to_numpy()
                ax.fill_between(x, s["mean"] - T975 * s.se, s["mean"] + T975 * s.se,
                                color=SERIES[i], alpha=0.12, lw=0, zorder=2)
                ax.plot(x, s["mean"], color=SERIES[i], lw=2, marker="o", ms=3.5, zorder=3, label=lab)
            ax.set_xticks(range(len(gammas)), [f"{g:g}" for g in gammas])
            ax.set_title(f"{CLASS_LABELS[klass]} · n = {n:,}", loc="left")
            if r == 1:
                ax.set_xlabel("γ (weight on policy value; 1 = pure policy learning)")
            if c == 0:
                ax.set_ylabel("Gain over Arm 2\n(extra purchases per 1,000)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out, "fig_gamma_curves")


def dot_panel(ax, rows, series, value, lo, hi, order, colors):
    """Horizontal dot-and-whisker rows; series dodged within each row."""
    k = len(series)
    offsets = np.linspace(-0.22, 0.22, k) if k > 1 else [0.0]
    zero_line(ax, "x")
    top = len(order) - 1                                         # first row at the top; no invert_yaxis:
    for j, (key, lab) in enumerate(series):                      # with sharey it flips once per panel
        s = rows[rows["series"] == key].set_index("row").reindex(order)
        y = top - np.arange(len(order)) - offsets[j]
        ax.errorbar(s[value], y, xerr=[s[value] - s[lo], s[hi] - s[value]], fmt=MARKERS[j % 3], ms=5,
                    color=colors[j], mfc=colors[j], mec="white", mew=0.8, elinewidth=1.6, capsize=0,
                    label=lab, zorder=3)
    ax.set_yticks(top - np.arange(len(order)), [COST_LABELS[o] for o in order])
    ax.grid(axis="y", visible=False)


def fig_hard_vs_smooth(hs: pd.DataFrame, out: Path):
    arms = [("Arm 2 CATE", "Arm 2: CATE"), ("Arm 3 budget PT-CATE", "Arm 3: budget PT-CATE"),
            ("Arm 4 Frauen + allocator", "Arm 4: Frauen et al. + allocator")]
    order = list(COST_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharex=True, sharey=True)
    for ax, klass in zip(axes, ("linear", "segment")):
        rows = hs[hs.klass == klass].rename(columns={"arm": "series", "cost": "row"})
        dot_panel(ax, rows, arms, "mean", "lo", "hi", order, SERIES)
        ax.set_title(CLASS_LABELS[klass], loc="left")
    fig.supxlabel("Hard − smooth deployment (extra purchases per 1,000; > 0: hard is better)",
                  fontsize=9, color=TEXT2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "fig_hard_vs_smooth")


def fig_gain_by_cost(bc: pd.DataFrame, out: Path, deploy="hard"):
    d = bc[bc.deploy == deploy].copy()
    d["series"] = d.n_train
    order = list(COST_LABELS)
    sizes = [(20000, "n = 20,000"), (100000, "n = 100,000")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharex=True, sharey=True)
    for ax, klass in zip(axes, ("linear", "segment")):
        rows = d[d.klass == klass].rename(columns={"cost": "row"})
        dot_panel(ax, rows, sizes, "mean", "lo", "hi", order, SERIES)
        ax.set_title(CLASS_LABELS[klass], loc="left")
    fig.supxlabel(f"Arm 3 − Arm 2, {deploy} deployment (extra purchases per 1,000; > 0: PT-CATE is better)",
                  fontsize=9, color=TEXT2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "fig_gain_by_cost")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Simulation figures")
    ap.add_argument("--tables", default="results/simulation/tables")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args(argv)
    t, out = Path(args.tables), Path(args.out)
    style()
    fig_gamma_curves(pd.read_csv(t / "gamma_curves.csv"), out)
    fig_hard_vs_smooth(pd.read_csv(t / "hard_minus_smooth.csv"), out)
    fig_gain_by_cost(pd.read_csv(t / "by_cost.csv"), out)
    print("written:", sorted(p.name for p in out.glob("fig_*")))


if __name__ == "__main__":
    main()
