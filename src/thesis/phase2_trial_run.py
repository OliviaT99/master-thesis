"""Phase 2 trial run on X5: every arm on train/validation, with timings.

Purpose: (1) check the whole pipeline runs end to end on real data, (2) measure
the cost of one fit per arm to size the simulation study, (3) a first,
EXPLORATORY look at validation values. The test split is not read.

Arms (decision D3 plus the supervisor's gamma = 1 request, 5 Dec 2026):
  B0 random, B1 cost-only, Arm 1 predictive mu1, Arm 2 ridge DR-CATE (gamma=0),
  Arm 2b ridge DR-CATE with the penalty chosen on validation policy value,
  Arm 3 budget PT-CATE (gamma and kappa selected on validation),
  Arm 3b pure budget-policy learning (gamma = 1, same ridge penalty),
  Arm 4 Frauen PT-CATE + same allocator (gamma selected on validation).
Deployment (revised D1): smooth AND hard reported for every arm.

Temperatures: scores on the CATE scale (Arms 2, 3, 3b, 4) share
T = kappa * IQR(ref/c) on train, ref = cross-fitted T-learner mu1 - mu0 (D2 revised). Arm 1 is on a probability
scale and gets its own T = kappa * IQR(mu1/c). B1's constant score is deployed
hard only (its smooth policy is undefined up to scale).

Run from the repo root (needs torch + lightning for Arm 4, else --skip-arm4):
    python -m thesis.phase2_trial_run
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from thesis.arm2_arm3.train import (DELTA_OVER_T, deploy, design, fit_budget_ptcate, reference_temperature,
                                     ridge_fit, tune_ridge_on_policy)
from thesis.evaluation.policy import CostModel, dr_value, hard_allocation, smooth_allocation
from thesis.nuisance import NuisanceFit

NON_FEATURES = ["client_id", "treatment_flg", "target", "cost_basket_raw"]
GAMMAS = [0.2, 0.4, 0.8, 0.9, 0.98]
KAPPAS = [0.02, 0.05]


def _timed(fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t


def run(tr, va, propensity=0.4998, q=0.3, cost_ks=(0.0, 1.0), skip_arm4=False, arm4_overrides=None,
        gammas=GAMMAS, kappas=KAPPAS, folds=5):
    feats = [c for c in tr.columns if c not in NON_FEATURES]
    Xtr, Xva = tr[feats].to_numpy(float), va[feats].to_numpy(float)
    Xd_tr, Xd_va = design(Xtr), design(Xva)
    timings = []

    nf = NuisanceFit(propensity=propensity, n_folds=folds)
    fit_tr, t = _timed(nf.fit_crossfit, Xtr, tr["target"].to_numpy(), tr["treatment_flg"].to_numpy())
    timings.append(dict(step="nuisances (cross-fit)", seconds=t, fits=1))
    fit_va = nf.evaluate(Xva, va["target"].to_numpy(), va["treatment_flg"].to_numpy())
    Gtr, Gva = fit_tr["gamma"], fit_va["gamma"]

    rcv, t = _timed(RidgeCV(alphas=np.logspace(-2, 7, 37)).fit, Xtr, Gtr)
    alpha = float(rcv.alpha_)
    theta0 = ridge_fit(Xd_tr, Gtr, alpha)
    timings.append(dict(step="Arm 2 ridge (alpha by GCV)", seconds=t, fits=1))

    # Arm 4: budget-free training, so one fit per gamma serves every cost/budget scenario.
    arm4 = {}
    if not skip_arm4:
        from thesis.arm2_arm3.arm4_frauen import fit_frauen_ptcate
        for gamma in [0.0] + list(gammas):
            pred, t = _timed(fit_frauen_ptcate, Xtr, Gtr, gamma, 0, arm4_overrides)
            arm4[gamma] = (pred(Xtr), pred(Xva))
            timings.append(dict(step=f"Arm 4 Frauen fit gamma={gamma}", seconds=t, fits=1))

    rows, errors = [], []

    def record(k, kappa, arm, gamma, pol, extra=None):
        for mode, pi in pol.items():
            v, se = dr_value(pi, Gva)
            rows.append(dict(k=k, q=q, kappa=kappa, arm=arm, gamma=gamma, deploy=mode,
                             value_per_1000=1000 * v, se_per_1000=1000 * se,
                             treated_frac=float(np.mean(pi)), **(extra or {})))

    for k in cost_ks:
        cm = CostModel(k).fit(tr["cost_basket_raw"])
        ctr, cva = cm(tr["cost_basket_raw"]), cm(va["cost_basket_raw"])
        record(k, None, "B0 random", None, {"hard": np.full(len(cva), min(1.0, q / cva.mean()))})
        record(k, None, "B1 cost-only", None, {"hard": hard_allocation(np.ones(len(cva)), cva, q)})
        mu1_tr, mu1_va = fit_tr["mu1"], fit_va["mu1"]
        for kappa in kappas:
            T = reference_temperature(fit_tr["mu1"] - fit_tr["mu0"], ctr, kappa)
            T1 = kappa * np.subtract(*np.percentile(mu1_tr / ctr, [75, 25]))
            p1, _ = smooth_allocation(mu1_va, cva, q, T1, DELTA_OVER_T * T1)
            record(k, kappa, "Arm 1 predictive", None, {"smooth": p1, "hard": hard_allocation(mu1_va, cva, q)})
            record(k, kappa, "Arm 2 CATE", 0.0, deploy(theta0, Xd_va, cva, q, T))
            a2b, th2b, _ = tune_ridge_on_policy(Xd_tr, Gtr, Xd_va, Gva, cva, q, T)
            record(k, kappa, "Arm 2b CATE, penalty tuned for policy", 0.0, deploy(th2b, Xd_va, cva, q, T),
                   dict(alpha=a2b))
            for gamma in list(gammas) + [1.0]:
                arm = "Arm 3b pure policy (gamma=1)" if gamma == 1.0 else "Arm 3 budget PT-CATE"
                try:
                    (theta, stages), t = _timed(fit_budget_ptcate, Xd_tr, Gtr, ctr, q, gamma, T, alpha, theta0)
                except FloatingPointError as e:       # recorded, never silently dropped
                    errors.append(dict(k=k, kappa=kappa, arm=arm, gamma=gamma, error=str(e)))
                    continue
                timings.append(dict(step=f"Arm 3 fit k={k} kappa={kappa} gamma={gamma}", seconds=t, fits=1))
                record(k, kappa, arm, gamma, deploy(theta, Xd_va, cva, q, T),
                       dict(converged=bool(stages[-1]["converged"]), grad_max=stages[-1]["grad_max"], n_eff=stages[-1]["n_eff"],
                            coef_change=float(np.linalg.norm(theta - theta0)), T=T))
            for gamma, (_, g_va) in arm4.items():
                p, _ = smooth_allocation(g_va, cva, q, T, DELTA_OVER_T * T)
                record(k, kappa, "Arm 4 Frauen + allocator", gamma, {"smooth": p, "hard": hard_allocation(g_va, cva, q)})

    values = pd.DataFrame(rows)
    # Validation selection (exploratory): best gamma (and kappa) per arm, k and deployment mode.
    sel_rows = []
    for (k, arm, mode), d in values.groupby(["k", "arm", "deploy"], dropna=False):
        b = d.loc[d.value_per_1000.idxmax()]
        sel_rows.append(dict(k=k, arm=arm, deploy=mode, best_gamma=b.gamma, best_kappa=b.kappa,
                             value_per_1000=b.value_per_1000, se_per_1000=b.se_per_1000))
    selected = pd.DataFrame(sel_rows).sort_values(["k", "deploy", "value_per_1000"], ascending=[True, True, False])
    tim = pd.DataFrame(timings)
    a3 = tim[tim.step.str.startswith("Arm 3")].seconds
    a4 = tim[tim.step.str.startswith("Arm 4")].seconds
    summary = dict(n_train=len(tr), n_validation=len(va), n_features=len(feats), ridge_alpha=alpha,
                   arm3_seconds_per_fit_median=float(a3.median()) if len(a3) else None,
                   arm4_seconds_per_fit_median=float(a4.median()) if len(a4) else None,
                   nuisance_seconds=float(tim.seconds.iloc[0]),
                   arm3_all_converged=bool(values.loc[values.arm.str.startswith("Arm 3"), "converged"].fillna(True).all()))
    summary.update(ridge_alpha_at_grid_edge=bool(alpha in (1e-2, 1e7)), failed_fits=len(errors))
    return dict(values=values, selected=selected, timings=tim, errors=pd.DataFrame(errors)), summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 2 X5 trial run (train/validation only)")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--skip-arm4", action="store_true")
    args = ap.parse_args(argv)
    tr = pd.read_parquet(Path(args.processed) / "train.parquet")
    va = pd.read_parquet(Path(args.processed) / "validation.parquet")
    tables, summary = run(tr, va, skip_arm4=args.skip_arm4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        if t.empty:
            continue
        t.to_csv(out / f"phase2_trial_{name}.csv", index=False)
    (out / "phase2_trial_summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 180)
    print(tables["selected"].round(3).to_string(index=False), "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
