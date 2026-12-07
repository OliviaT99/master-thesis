"""Simulation analysis: Holm adjustment, intervals, and contrast bookkeeping."""
import numpy as np
import pandas as pd
import pytest

from thesis.simulation.analyse import ARM2, ARM3, analyse, holm, summarise


def test_holm_matches_hand_computation():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    # sorted 0.01, 0.03, 0.04, 0.20 -> 0.04, 0.09, 0.09 (monotone), 0.20
    assert np.allclose(holm(p), [0.04, 0.09, 0.09, 0.20])


def test_summarise_interval():
    s = summarise([1.0, 2.0, 3.0, 4.0])
    assert s["mean"] == 2.5 and s["lo"] < 2.5 < s["hi"] and s["n"] == 4


def test_primary_contrast_is_replicate_mean_over_costs():
    rows = []
    for rep in range(5):
        for cost in ("homogeneous", "basket"):
            for arm, v in ((ARM2, 0.010), (ARM3, 0.011 + 0.001 * rep)):
                for mode in ("smooth", "hard"):
                    rows.append(dict(cell=0, klass="linear", n_train=20000, rho=0.0, kind="none", rep=rep, cost=cost,
                                     arm=arm, deploy=mode, value=v, selected=True, pehe=0.0, gamma=0.0, kappa=0.02,
                                     val_value=v, converged=True, spend=0.3, clipped_share=0.0, seconds=1.0))
            for arm in ("Headroom: Arm 3 on true tau", "Oracle A_b(tau)", "Arm 2b CATE tuned for policy",
                        "Arm 3b pure policy (gamma=1)", "Arm 4 Frauen + allocator"):
                for mode in ("smooth", "hard"):
                    rows.append(dict(cell=0, klass="linear", n_train=20000, rho=0.0, kind="none", rep=rep, cost=cost,
                                     arm=arm, deploy=mode, value=0.02, selected=True, pehe=0.0, gamma=1.0, kappa=0.02,
                                     val_value=0.02, converged=True, spend=0.3, clipped_share=0.0, seconds=1.0))
    out = analyse(pd.DataFrame(rows))
    prim = out["primary"].set_index("deploy")
    assert prim.loc["hard", "mean"] == pytest.approx(3.0)     # (0.001 + 0.001 * mean(rep = 0..4)) * 1000
    assert len(out["primary"]) == 2
