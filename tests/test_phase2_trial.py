"""End-to-end trial run on a small synthetic RCT with X5's column layout (Arm 4 skipped)."""
import numpy as np
import pandas as pd
import pytest

from thesis.phase2_trial_run import run


def frame(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    base = 1 / (1 + np.exp(-(0.4 + 0.6 * X[:, 0])))
    tau = 0.03 + 0.05 * np.tanh(2 * X[:, 1]) * (X[:, 2] > 0)
    a = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, np.clip(base + a * tau, 0, 1))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    df.insert(0, "client_id", [f"c{seed}_{i}" for i in range(n)])
    df.insert(1, "treatment_flg", a); df.insert(2, "target", y)
    df.insert(3, "cost_basket_raw", rng.lognormal(6, 0.6, n))
    return df


@pytest.mark.slow
def test_trial_run_end_to_end_without_arm4():
    tables, s = run(frame(20000, 0), frame(8000, 1), propensity=0.5, skip_arm4=True,
                    gammas=[0.5, 0.9], folds=3)
    v, sel = tables["values"], tables["selected"]
    arms = set(v.arm)
    assert {"B0 random", "B1 cost-only", "Arm 1 predictive", "Arm 2 CATE", "Arm 2b CATE, penalty tuned for policy",
            "Arm 3 budget PT-CATE", "Arm 3b pure policy (gamma=1)"} <= arms
    assert set(v.deploy) == {"smooth", "hard"}
    assert s["arm3_all_converged"] and s["arm3_seconds_per_fit_median"] > 0
    # every k has one selected row per (arm, deploy) combination present
    assert len(sel) == len(v.groupby(["k", "arm", "deploy"]))
