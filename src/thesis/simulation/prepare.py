"""Build the simulation covariate pool from real X5 (run once, on the thesis Mac).

Uses only TRAINING outcomes to calibrate the generator:
  * mu0: gradient-boosting control-arm purchase model fitted on real train (A=0),
    predicted for every customer in the pool and clipped to [0.01, 0.99];
  * L: the real linear DR score (ridge on cross-fitted DR pseudo-outcomes, penalty
    by GCV), predicted for every customer.
Validation and test outcomes are never used. The simulated outcomes later replace
the real ones entirely, so no real evaluation outcome enters the simulation.

    python -m thesis.simulation.prepare
writes data/simulation/pool.parquet and pool.json (features, alpha, hashes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import RidgeCV

from thesis.arm2_arm3.train import RIDGE_ALPHAS
from thesis.nuisance import DEFAULT_LEARNER, NuisanceFit

NON_FEATURES = ["client_id", "treatment_flg", "target", "cost_basket_raw"]


def build_pool(tr, va, te, propensity=0.4998):
    feats = [c for c in tr.columns if c not in NON_FEATURES]
    X = {s: d[feats].to_numpy(float) for s, d in (("train", tr), ("validation", va), ("test", te))}
    a, y = tr["treatment_flg"].to_numpy(), tr["target"].to_numpy()
    m0 = clone(DEFAULT_LEARNER).fit(X["train"][a == 0], y[a == 0])
    G = NuisanceFit(propensity=propensity).fit_crossfit(X["train"], y, a)["gamma"]
    ridge = RidgeCV(alphas=RIDGE_ALPHAS).fit(X["train"], G)
    parts = []
    for s, d in (("train", tr), ("validation", va), ("test", te)):
        part = d[["client_id"] + feats].copy()
        part["basket"] = d["cost_basket_raw"].to_numpy()
        part["split"] = s
        part["mu0"] = np.clip(m0.predict_proba(X[s])[:, 1], 0.01, 0.99)
        part["L"] = ridge.predict(X[s])
        parts.append(part)
    pool = pd.concat(parts, ignore_index=True)
    meta = dict(features=feats, ridge_alpha=float(ridge.alpha_), n=len(pool),
                mu0_mean=float(pool.mu0.mean()), L_sd=float(pool.L.std()))
    return pool, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="data/simulation/pool.parquet")
    args = ap.parse_args(argv)
    p = Path(args.processed)
    frames = [pd.read_parquet(p / f"{s}.parquet") for s in ("train", "validation", "test")]
    pool, meta = build_pool(*frames)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(out, index=False)
    meta["sha256_inputs"] = {s: hashlib.sha256((p / f"{s}.parquet").read_bytes()).hexdigest()
                             for s in ("train", "validation", "test")}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "features"}, indent=2))


if __name__ == "__main__":
    main()
