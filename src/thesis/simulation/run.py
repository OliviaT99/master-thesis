"""Simulation study runner (design v2): one replicate = one simulated dataset.

Per replicate of an outcome cell (rho, nonlinear kind, score class, n_train):
  1. draw A, Y on real covariates (train/validation subsamples; test uses true tau);
  2. stage 1: cross-fitted gradient-boosting nuisances, DR pseudo-outcomes;
  3. Arm 4 (Frauen) is budget-free: trained once per gamma, reused for all costs;
  4. for every cost structure: all arms, each arm's settings chosen by
     VALIDATION smooth DR value (D1 revised: the chosen setting is then
     evaluated with smooth AND hard deployment), evaluated on the test cohort
     with the TRUE effect (no DR noise).

Every candidate setting (gamma, kappa, alpha) is evaluated on test, with
`selected` marking the one chosen on validation: analyses of the SELECTED method
filter on it; value-vs-gamma curves use all rows. Arm 3's grid includes
gamma = 0, so validation can fall back to plain CATE (as Frauen's grid does).

Reference points per cost structure: the unrestricted oracle A_b(tau) and the
in-class headroom ("Arm 3 on true tau"): budget PT-CATE with gamma = 1 trained
on the true effect, same class and penalty, settings chosen on true validation
value. PT-CATE's gain is reported relative to that headroom.

Usage (from the repo root, after `python -m thesis.simulation.prepare`):
    python -m thesis.simulation.run --reps 20 --jobs 7
Each finished replicate is written to results/simulation/raw/; a rerun skips it.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from thesis.arm2_arm3.train import (DELTA_OVER_T, RIDGE_ALPHAS, design, fit_budget_ptcate, reference_temperature,
                                     ridge_fit, tune_ridge_on_policy)
from thesis.evaluation.policy import hard_allocation, smooth_allocation
from thesis.nuisance import NuisanceFit
from thesis.simulation.dgp import Pool, clip_effect, costs, draw_outcomes, segment_design, true_effect

GAMMAS = (0.2, 0.4, 0.8, 0.9, 0.98)
KAPPAS = (0.02, 0.05)
Q = 0.3
COSTS = ("homogeneous", "basket", "tiers", "effect_pos", "effect_neg")
SEED = 20261205
ARM4_REFERENCE_N = 100_000


def default_cells():
    """Outcome cells: 4 misspecification settings x 2 score classes x 2 sample sizes."""
    spec = [(0.0, "none"), (0.5, "other"), (0.8, "other"), (0.5, "cutoff")]
    cells = []
    for (rho, kind), klass, n in itertools.product(spec, ("linear", "segment"), (20_000, 100_000)):
        cells.append(dict(rho=rho, kind=kind, klass=klass, n_train=n, scale=0.02))
    return [dict(c, cell=i) for i, c in enumerate(cells)]


def _ridge_alpha(Z, G):
    from sklearn.linear_model import RidgeCV
    return float(RidgeCV(alphas=RIDGE_ALPHAS).fit(Z, G).alpha_)


def run_replicate(pool: Pool, cell: dict, rep: int, gammas=GAMMAS, kappas=KAPPAS, cost_structures=COSTS,
                  folds=5, skip_arm4=False, arm4_overrides=None, n_val_ratio=0.4):
    t0 = time.perf_counter()
    rng = np.random.default_rng([SEED, cell["cell"], rep])
    tr_all, va_all = np.flatnonzero(pool.split == "train"), np.flatnonzero(pool.split == "validation")
    te = np.flatnonzero(pool.split == "test")
    tr = rng.choice(tr_all, size=min(cell["n_train"], len(tr_all)), replace=False)
    va = rng.choice(va_all, size=min(int(n_val_ratio * cell["n_train"]), len(va_all)), replace=False)

    tau_raw = true_effect(pool, cell["rho"], cell["kind"], cell["scale"])
    tau = clip_effect(pool.mu0, tau_raw)
    a_tr, y_tr = draw_outcomes(rng, pool.mu0[tr], tau[tr])
    a_va, y_va = draw_outcomes(rng, pool.mu0[va], tau[va])

    # Score class: design matrices (intercept added by `design`)
    if cell["klass"] == "linear":
        Z = pool.X
    else:
        Z, _ = segment_design(pool)
    Zd = design(Z)

    nf = NuisanceFit(propensity=0.5, n_folds=folds, seed=rep)
    f_tr = nf.fit_crossfit(pool.X[tr], y_tr, a_tr)
    f_va = nf.evaluate(pool.X[va], y_va, a_va)
    G_tr, G_va = f_tr["gamma"], f_va["gamma"]
    ref_tr = f_tr["mu1"] - f_tr["mu0"]                       # T reference (D2 revised)
    mu1 = {"tr": f_tr["mu1"], "va": f_va["mu1"], "te": nf._predict(nf.m1_, pool.X[te])}

    alpha = _ridge_alpha(Z[tr], G_tr)
    theta2 = ridge_fit(Zd[tr], G_tr, alpha)

    arm4 = {}
    if not skip_arm4:
        import torch
        from thesis.arm2_arm3.arm4_frauen import fit_frauen_ptcate
        torch.set_num_threads(1)
        # Frauen's config fixes epochs (tuned for n ~ 32k); at small n that leaves too few
        # optimiser steps (pilot: gamma=0 PEHE 78.7e-4 at n=20k vs 8.1e-4 at 100k). Hold the
        # number of steps at the n = 100k level, so Arm 4 is not handicapped by sample size.
        factor = max(1, round(ARM4_REFERENCE_N / len(tr)))
        from thesis.arm2_arm3.arm4_frauen import FRAUEN_REAL_DR_CONFIG as F
        ov = {k: F[k] * factor for k in ("epoch_init", "epoch_prob", "epoch_combined")}
        ov.update(arm4_overrides or {})
        for g in (0.0,) + tuple(gammas):
            pred = fit_frauen_ptcate(Z[tr], G_tr, g, seed=rep, config_overrides=ov)
            arm4[g] = {"va": pred(Z[va]), "te": pred(Z[te])}

    rows = []
    for cs in cost_structures:
        c = costs(pool, cs, tau=tau)
        c_tr, c_va, c_te = c[tr], c[va], c[te]
        tau_te, tau_va = tau[te], tau[va]

        def evaluate(arm, score_te, T, extra, score_kind="cate"):
            pol = {"hard": hard_allocation(score_te, c_te, Q)}
            if T is not None:
                pol["smooth"], _ = smooth_allocation(score_te, c_te, Q, T, DELTA_OVER_T * T)
            for mode, pi in pol.items():
                rows.append(dict(cell=cell["cell"], rep=rep, cost=cs, arm=arm, deploy=mode,
                                 value=float(np.mean(pi * tau_te)), spend=float(np.mean(c_te * pi)),
                                 treated=float(np.mean(pi)),
                                 pehe=float(np.mean((score_te - tau_te) ** 2)) if score_kind == "cate" else np.nan,
                                 **extra))

        def val_value(score_va, T, truth=False):
            p, _ = smooth_allocation(score_va, c_va, Q, T, DELTA_OVER_T * T)
            return float(np.mean(p * (tau_va if truth else G_va)))

        # Reference points and baselines (no selection)
        rows.append(dict(cell=cell["cell"], rep=rep, cost=cs, arm="Oracle A_b(tau)", deploy="hard",
                         value=float(np.mean(hard_allocation(tau_te, c_te, Q) * tau_te)), spend=np.nan,
                         treated=np.nan, pehe=0.0, selected=True))
        pi0 = np.full(len(te), min(1.0, Q / c_te.mean()))                     # uniform random treatment
        rows.append(dict(cell=cell["cell"], rep=rep, cost=cs, arm="B0 random", deploy="hard",
                         value=float(np.mean(pi0 * tau_te)), spend=float(np.mean(c_te * pi0)),
                         treated=float(pi0.mean()), pehe=np.nan, selected=True))
        evaluate("B1 cost-only", np.ones(len(te)), None, dict(selected=True), "none")

        # Candidate configurations per arm: (val_value, test score, T, extra)
        cands = {k: [] for k in ("Arm 1 predictive", "Arm 2 CATE", "Arm 2b CATE tuned for policy",
                                 "Arm 3 budget PT-CATE", "Arm 3b pure policy (gamma=1)",
                                 "Arm 4 Frauen + allocator", "Headroom: Arm 3 on true tau")}
        for kappa in kappas:
            T = reference_temperature(ref_tr, c_tr, kappa)
            T1 = kappa * np.subtract(*np.percentile(mu1["tr"] / c_tr, [75, 25]))
            cands["Arm 1 predictive"].append((val_value(mu1["va"], T1), mu1["te"], T1, dict(kappa=kappa)))
            cands["Arm 2 CATE"].append((val_value(Zd[va] @ theta2, T), Zd[te] @ theta2, T, dict(kappa=kappa, alpha=alpha)))
            a2b, th2b, _ = tune_ridge_on_policy(Zd[tr], G_tr, Zd[va], G_va, c_va, Q, T)
            cands["Arm 2b CATE tuned for policy"].append((val_value(Zd[va] @ th2b, T), Zd[te] @ th2b, T,
                                                          dict(kappa=kappa, alpha=a2b)))
            cands["Arm 3 budget PT-CATE"].append((val_value(Zd[va] @ theta2, T), Zd[te] @ theta2, T,
                                                  dict(kappa=kappa, gamma=0.0, alpha=alpha, converged=True)))
            for g in tuple(gammas) + (1.0,):
                try:
                    th, st = fit_budget_ptcate(Zd[tr], G_tr, c_tr, Q, g, T, alpha, theta2)
                except FloatingPointError:
                    continue
                arm = "Arm 3b pure policy (gamma=1)" if g == 1.0 else "Arm 3 budget PT-CATE"
                cands[arm].append((val_value(Zd[va] @ th, T), Zd[te] @ th, T,
                                   dict(kappa=kappa, gamma=g, alpha=alpha, converged=bool(st[-1]["converged"]))))
            try:
                th, st = fit_budget_ptcate(Zd[tr], tau[tr], c_tr, Q, 1.0, T, alpha, theta2)
                cands["Headroom: Arm 3 on true tau"].append((val_value(Zd[va] @ th, T, truth=True), Zd[te] @ th, T,
                                                             dict(kappa=kappa, gamma=1.0)))
            except FloatingPointError:
                pass
            for g, s in arm4.items():
                cands["Arm 4 Frauen + allocator"].append((val_value(s["va"], T), s["te"], T, dict(kappa=kappa, gamma=g)))
        for arm, cl in cands.items():
            if not cl:
                continue
            best = max(range(len(cl)), key=lambda i: cl[i][0])
            kind = "none" if arm.startswith(("Arm 1", "Headroom")) else "cate"   # headroom score scale is arbitrary
            for i, (vv, score_te, T, extra) in enumerate(cl):
                evaluate(arm, score_te, T, dict(extra, selected=(i == best), val_value=vv), kind)

    out = pd.DataFrame(rows)
    for k in ("rho", "kind", "klass", "n_train", "scale"):
        out[k] = cell[k]
    out["clipped_share"] = float(np.mean(np.abs(tau - tau_raw) > 1e-12))   # exact != counts rounding noise
    out["seconds"] = time.perf_counter() - t0
    return out


def _task(pool_path, features, cell, rep, out_dir, skip_arm4):
    from threadpoolctl import threadpool_limits
    path = Path(out_dir) / f"cell{cell['cell']:02d}_rep{rep:03d}.csv"
    if path.exists():
        return str(path), "skipped"
    reader = pd.read_csv if str(pool_path).endswith(".csv") else pd.read_parquet
    pool = Pool.from_frame(reader(pool_path), features)
    with threadpool_limits(1):
        df = run_replicate(pool, cell, rep, skip_arm4=skip_arm4)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.rename(path)                                   # atomic: no half-written results
    return str(path), "done"


def main(argv=None):
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser(description="Simulation study (design v2)")
    ap.add_argument("--pool", default="data/simulation/pool.parquet")
    ap.add_argument("--out", default="results/simulation/raw")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--cells", type=str, default=None, help="comma-separated cell ids (default: all)")
    ap.add_argument("--skip-arm4", action="store_true")
    args = ap.parse_args(argv)
    meta = json.loads(Path(args.pool).with_suffix(".json").read_text())   # written by prepare
    cells = default_cells()
    if args.cells:
        keep = {int(c) for c in args.cells.split(",")}
        cells = [c for c in cells if c["cell"] in keep]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "cells.json").write_text(json.dumps(default_cells(), indent=2))
    tasks = [(c, r) for r in range(args.reps) for c in cells]      # replicate-major: early partial results
    print(f"{len(tasks)} replicate tasks on {args.jobs} workers")
    for path, status in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
            delayed(_task)(args.pool, meta["features"], c, r, out, args.skip_arm4) for c, r in tasks):
        print(status, path, flush=True)


if __name__ == "__main__":
    main()
