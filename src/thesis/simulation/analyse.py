"""Analysis of the simulation study exactly as fixed in docs/simulation_design_v2.md.

    python -m thesis.simulation.analyse            # writes results/simulation/tables/*

Unit of inference: the replicate. Each replicate's contrast is first averaged over
the 5 cost structures (primary) or kept per cost structure (secondary), then the
20 replicate values give a mean and a 95% t-interval. All values: true policy
value per 1,000 eligible customers on the test cohort.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ARM2, ARM2B, ARM3, ARM3B, ARM4 = ("Arm 2 CATE", "Arm 2b CATE tuned for policy", "Arm 3 budget PT-CATE",
                                  "Arm 3b pure policy (gamma=1)", "Arm 4 Frauen + allocator")
HEAD, ORACLE = "Headroom: Arm 3 on true tau", "Oracle A_b(tau)"
CELL_KEYS = ["cell", "klass", "n_train", "rho", "kind"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def summarise(x):
    x = np.asarray(x, float)
    n, m = len(x), x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    p = 2 * stats.t.sf(abs(m / se), n - 1) if se > 0 else np.nan
    return dict(mean=m, lo=m - h, hi=m + h, se=se, p=p, n=n)


def wide(sel, deploy=None, by_cost=False):
    """Selected values per replicate: rows = (cell, rep[, cost]), columns = arms (x1000)."""
    s = sel if deploy is None else sel[(sel.deploy == deploy) | (sel.arm.isin([ORACLE, "B0 random", "B1 cost-only"]))]
    idx = CELL_KEYS + ["rep"] + (["cost"] if by_cost else [])
    w = s.pivot_table(index=idx, columns="arm", values="value", aggfunc="mean") * 1000
    return w


def contrast_table(w, a, b, label):
    rows = []
    for key, g in (w[a] - w[b]).groupby(level=CELL_KEYS):
        rows.append(dict(zip(CELL_KEYS, key), contrast=label, **summarise(g.values)))
    return pd.DataFrame(rows)


def analyse(df: pd.DataFrame):
    sel = df[df.selected.astype(str) == "True"].copy()
    out = {}

    # ---- Primary: Arm 3 - Arm 2 per cell and deployment, Holm over 32 contrasts
    prim = []
    for mode in ("smooth", "hard"):
        t = contrast_table(wide(sel, mode), ARM3, ARM2, "Arm 3 - Arm 2")
        t["deploy"] = mode
        prim.append(t)
    prim = pd.concat(prim, ignore_index=True)
    prim["p_holm"] = holm(prim.p.values)
    out["primary"] = prim

    # ---- Secondary 1: headroom and share recovered (ratio of replicate means; descriptive)
    sec = []
    for mode in ("smooth", "hard"):
        w = wide(sel, mode)
        for key, g in w.groupby(level=CELL_KEYS):
            gain, head = (g[ARM3] - g[ARM2]).mean(), (g[HEAD] - g[ARM2]).mean()
            sec.append(dict(zip(CELL_KEYS, key), deploy=mode, gain=gain, headroom=head,
                            share_recovered=gain / head if abs(head) > 1e-9 else np.nan,
                            oracle_gap_arm2=(g[ORACLE] - g[ARM2]).mean(),
                            arm2_value=g[ARM2].mean(), oracle_value=g[ORACLE].mean()))
    out["headroom"] = pd.DataFrame(sec)

    # ---- Secondary 2: Arm 3 vs 2b, 3b, 4 (and 4 vs 2)
    s2 = []
    for mode in ("smooth", "hard"):
        w = wide(sel, mode)
        for a, b, lab in ((ARM3, ARM2B, "Arm 3 - Arm 2b"), (ARM3, ARM3B, "Arm 3 - Arm 3b (gamma=1)"),
                          (ARM3, ARM4, "Arm 3 - Arm 4"), (ARM2B, ARM2, "Arm 2b - Arm 2"),
                          (ARM4, ARM2, "Arm 4 - Arm 2")):
            t = contrast_table(w, a, b, lab)
            t["deploy"] = mode
            s2.append(t)
    out["comparators"] = pd.concat(s2, ignore_index=True)

    # ---- Secondary 3: hard - smooth gap by arm, class and cost structure
    s3 = []
    for arm in (ARM2, ARM2B, ARM3, ARM3B, ARM4):
        a = sel[sel.arm == arm].pivot_table(index=CELL_KEYS + ["rep", "cost"], columns="deploy", values="value") * 1000
        gap = (a["hard"] - a["smooth"]).rename("gap").reset_index()
        for (klass, cost), g in gap.groupby(["klass", "cost"]):
            per_rep = g.groupby(["cell", "rep"]).gap.mean()      # average over cells within class
            s3.append(dict(arm=arm, klass=klass, cost=cost, **summarise(per_rep.groupby(level="rep").mean().values)))
    out["hard_minus_smooth"] = pd.DataFrame(s3)

    # ---- Secondary 4: value-vs-gamma curves (all candidates; kappa chosen per gamma on validation)
    cand = df[df.arm.isin([ARM3, ARM3B, ARM4])].copy()
    cand["family"] = np.where(cand.arm == ARM4, "Frauen (Arm 4)", "Budget PT-CATE (Arm 3/3b)")
    best_k = (cand.sort_values("val_value").groupby(CELL_KEYS + ["rep", "cost", "family", "gamma", "deploy"]).tail(1))
    ref = sel[sel.arm == ARM2][CELL_KEYS + ["rep", "cost", "deploy", "value"]].rename(columns={"value": "arm2"})
    curves = best_k.merge(ref, on=CELL_KEYS + ["rep", "cost", "deploy"])
    curves["gain"] = (curves.value - curves.arm2) * 1000
    per_rep = curves.groupby(CELL_KEYS + ["family", "gamma", "deploy", "rep"]).gain.mean()
    out["gamma_curves"] = per_rep.groupby(level=CELL_KEYS + ["family", "gamma", "deploy"]).agg(
        mean="mean", se=lambda x: x.std(ddof=1) / np.sqrt(len(x))).reset_index()

    # ---- Secondary 5: per cost structure (Arm 3 - Arm 2), PEHE, diagnostics
    s5 = []
    for mode in ("smooth", "hard"):
        w = wide(sel, mode, by_cost=True)
        d = (w[ARM3] - w[ARM2]).rename("d").reset_index()
        for (cost, klass, n), g in d.groupby(["cost", "klass", "n_train"]):
            s5.append(dict(deploy=mode, cost=cost, klass=klass, n_train=n,
                           **summarise(g.groupby("rep").d.mean().values)))
    out["by_cost"] = pd.DataFrame(s5)
    pehe = sel[(sel.deploy == "hard") & sel.arm.isin([ARM2, ARM2B, ARM3, ARM3B, ARM4])]
    out["pehe"] = (pehe.groupby(["klass", "n_train", "rho", "kind", "arm"]).pehe.mean() * 1e4).unstack("arm").reset_index()
    out["diagnostics"] = pd.DataFrame([dict(
        replicates=int(df.groupby(["cell", "rep"]).ngroups),
        candidate_fits=int(df.converged.notna().sum()),
        non_converged_candidates=int((df.converged.astype(str) == "False").sum()),
        non_converged_selected=int((sel.converged.astype(str) == "False").sum()),
        max_clipped_share=float(df.clipped_share.max()),
        max_spend=float(df.spend.max()),
        core_hours=float(df.groupby(["cell", "rep"]).seconds.first().sum() / 3600))])
    sel_g = sel[sel.arm.isin([ARM3, ARM4]) & (sel.deploy == "hard")]
    out["selected_gamma"] = sel_g.groupby(["arm", "klass", "n_train", "rho", "kind"]).gamma.value_counts(normalize=True).unstack(fill_value=0).round(3).reset_index()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Analyse the simulation study (design v2)")
    ap.add_argument("--raw", default="results/simulation/raw")
    ap.add_argument("--out", default="results/simulation/tables")
    args = ap.parse_args(argv)
    files = sorted(Path(args.raw).glob("cell*_rep*.csv"))
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    tables = analyse(df)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    p = tables["primary"]
    print(p[["deploy", "klass", "n_train", "rho", "kind", "mean", "lo", "hi", "p_holm"]].round(3).to_string(index=False))
    print(json.dumps(tables["diagnostics"].iloc[0].to_dict(), indent=2))


if __name__ == "__main__":
    main()
