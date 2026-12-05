"""Simulation design v2: the DGP knobs mean what they claim; the runner's invariants hold."""
import numpy as np
import pandas as pd
import pytest

from thesis.simulation.dgp import (Pool, TAU_BAR, clip_effect, costs, nonlinear_component, segment_design,
                                   true_effect)
from thesis.simulation.run import default_cells, run_replicate, _task

FEATS = ["card_tenure_days", "age", "avg_basket_value", "recency_days", "x4", "x5"]


def synthetic_pool(n=9000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(FEATS)))
    split = np.array(["train"] * (n // 2) + ["validation"] * (n // 5) + ["test"] * (n - n // 2 - n // 5))
    L = 0.02 * X[:, 0] - 0.015 * X[:, 3] + 0.01 * X[:, 4]
    mu0 = 1 / (1 + np.exp(-(0.4 + 0.5 * X[:, 2])))
    return Pool(X=X, features=FEATS, basket=np.exp(6 + 0.6 * X[:, 2] + 0.3 * rng.normal(size=n)),
                split=split, mu0=mu0, L=L)


@pytest.mark.parametrize("kind", ["other", "cost", "cutoff"])
def test_nonlinear_part_is_orthogonal_to_every_linear_function(kind):
    pool = synthetic_pool()
    N = nonlinear_component(pool, kind)
    A = np.column_stack([np.ones(len(N)), pool.X])
    assert np.max(np.abs(A.T @ N)) / len(N) < 1e-10 and abs(N.std() - 1) < 1e-12


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.8])
def test_rho_is_the_share_a_linear_score_cannot_represent(rho):
    pool = synthetic_pool()
    tau = true_effect(pool, rho, "other", scale=0.02)
    A = np.column_stack([np.ones(len(tau)), pool.X])
    fit = A @ np.linalg.lstsq(A, tau, rcond=None)[0]
    unexplained = np.var(tau - fit) / np.var(tau)
    assert unexplained == pytest.approx(rho, abs=1e-9)
    assert tau.mean() == pytest.approx(TAU_BAR, abs=1e-12)


def test_cost_structures_are_mean_one_positive_and_shaped():
    pool = synthetic_pool()
    tau = true_effect(pool, 0.5, "other", 0.02)
    for s in ("homogeneous", "basket", "tiers", "effect_pos", "effect_neg"):
        c = costs(pool, s, tau=tau)
        assert c.mean() == pytest.approx(1.0) and (c > 0).all()
    assert len(np.unique(costs(pool, "tiers"))) == 3
    assert np.corrcoef(costs(pool, "effect_pos", tau), tau)[0, 1] > 0.5
    assert np.corrcoef(costs(pool, "effect_neg", tau), tau)[0, 1] < -0.5


def test_segment_class_has_nine_cells_and_mass_ties():
    D, cell = segment_design(synthetic_pool())
    assert D.shape[1] == 8 and len(np.unique(cell)) == 9
    assert (D.sum(1) <= 1).all() and np.bincount(cell).min() > 500


def test_clipping_keeps_probabilities_valid():
    pool = synthetic_pool()
    tau = clip_effect(pool.mu0, true_effect(pool, 0.8, "other", 0.5))   # huge scale forces clipping
    p1 = pool.mu0 + tau
    assert p1.min() >= 0.005 - 1e-12 and p1.max() <= 0.995 + 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("klass", ["linear", "segment"])
def test_replicate_invariants(klass):
    pool = synthetic_pool(12000)
    cell = dict(cell=99, rho=0.5, kind="cutoff", klass=klass, n_train=4000, scale=0.02)
    df = run_replicate(pool, cell, rep=0, gammas=(0.5, 0.9), cost_structures=("homogeneous", "tiers"),
                       folds=3, skip_arm4=True)
    assert {"Oracle A_b(tau)", "B0 random", "B1 cost-only", "Arm 1 predictive", "Arm 2 CATE",
            "Arm 2b CATE tuned for policy", "Arm 3 budget PT-CATE", "Arm 3b pure policy (gamma=1)",
            "Headroom: Arm 3 on true tau"} <= set(df.arm)
    for cs, d in df.groupby("cost"):
        oracle = d.loc[d.arm == "Oracle A_b(tau)", "value"].iloc[0]
        assert (d.value <= oracle + 1e-12).all()                  # nothing beats the unrestricted oracle
        assert (d.spend.dropna() <= 0.3 + 1e-9).all()             # budget holds in every policy
    assert set(df.deploy) == {"hard", "smooth"}
    sel = df[df.selected]
    # exactly one selected setting per arm, cost and deployment mode
    assert (sel.groupby(["cost", "arm", "deploy"]).size() == 1).all()
    # Arm 3 can fall back to gamma = 0, so on validation it is never below Arm 2
    a3 = df[(df.arm == "Arm 3 budget PT-CATE") & (df.deploy == "hard")]
    a2 = df[(df.arm == "Arm 2 CATE") & (df.deploy == "hard")]
    for cs in a3.cost.unique():
        assert a3[a3.cost == cs].val_value.max() >= a2[a2.cost == cs].val_value.max() - 1e-15
    assert (0.0 in set(a3.gamma)) and df.loc[df.arm.str.startswith("Headroom"), "pehe"].isna().all()


def test_task_resumes_instead_of_recomputing(tmp_path):
    out = tmp_path / "raw"; out.mkdir()
    cell = default_cells()[0]
    (out / f"cell{cell['cell']:02d}_rep000.csv").write_text("done\n")
    assert _task("unused.parquet", FEATS, cell, 0, out, True)[1] == "skipped"


def test_prepare_builds_a_pool_without_using_validation_or_test_outcomes():
    from thesis.simulation.prepare import build_pool
    rng = np.random.default_rng(1)
    def frame(n, seed):
        r = np.random.default_rng(seed)
        df = pd.DataFrame(r.normal(size=(n, len(FEATS))), columns=FEATS)
        df.insert(0, "client_id", [f"c{seed}_{i}" for i in range(n)])
        df.insert(1, "treatment_flg", r.integers(0, 2, n)); df.insert(2, "target", r.integers(0, 2, n))
        df.insert(3, "cost_basket_raw", r.lognormal(6, .6, n))
        return df
    tr, va, te = frame(3000, 1), frame(1000, 2), frame(1500, 3)
    pool, meta = build_pool(tr, va, te, propensity=0.5)
    va2, te2 = va.copy(), te.copy()
    va2["target"], te2["target"] = 1 - va2["target"], 1 - te2["target"]     # flip held-out outcomes
    pool2, _ = build_pool(tr, va2, te2, propensity=0.5)
    assert np.allclose(pool.mu0, pool2.mu0) and np.allclose(pool.L, pool2.L)
    assert len(pool) == 5500 and meta["features"] == FEATS and pool.mu0.between(0.01, 0.99).all()


def test_clipped_share_counts_real_clipping_not_rounding():
    pool = synthetic_pool()
    raw = true_effect(pool, 0.5, "other", 0.02)
    clipped = clip_effect(pool.mu0, raw)
    assert np.mean(np.abs(clipped - raw) > 1e-12) < 0.01            # realistic scale: (almost) no clipping
    big = true_effect(pool, 0.5, "other", 0.5)
    assert np.mean(np.abs(clip_effect(pool.mu0, big) - big) > 1e-12) > 0.05
