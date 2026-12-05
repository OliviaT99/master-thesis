"""X5-calibrated semi-synthetic data-generating process (simulation design v2).

Covariates, costs and the baseline purchase model come from real X5; only the
treatment effect and the outcomes are simulated, so the true effect tau(x) is
known exactly. Every knob has one documented meaning:

* rho (misspecification): tau = tau_bar + s [sqrt(1-rho) L(x) + sqrt(rho) N_perp(x)].
  L is the standardised real linear DR score; N_perp is a pre-specified nonlinear
  function RESIDUALISED on [1, X] over the whole pool and standardised, so it is
  uncorrelated with every linear function of the features. Hence rho is exactly
  the share of heterogeneity variance a linear score cannot represent (on the pool).
* nonlinear component: "other" (unrelated to cost), "cost" (tied to basket value,
  hence to costs under basket-proportional costs), "cutoff" (concentrated near the
  budget cutoff of L, where it reorders customers: the Theorem 4.1 construction).
* score class: "linear" (continuous scores, near-zero tie mass) or "segment"
  (one-hot cells of recency x basket tertiles: mass ties by construction).
* cost structure: homogeneous, basket-proportional (k=1), three cost tiers, or
  correlated with the true effect (+/-). All normalised to mean 1 on the pool;
  all hypothetical scenarios (supervisor, 5 Dec 2026).
* sample size: n_train in {20k, 100k} subsampled from the real train split.

Outcomes: A ~ Bernoulli(1/2), Y ~ Bernoulli(clip(mu0 + A tau, [0.005, 0.995])).
The clipped effect is the ground truth (reported share clipped).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TAU_BAR = 0.031              # real X5 DR ATE (Phase 1)
CLIP = (0.005, 0.995)
TIER_COSTS = (0.5, 1.0, 1.5)


@dataclass
class Pool:
    """Real X5 covariate pool (all splits), prepared once by simulation.prepare."""
    X: np.ndarray            # standardised features, n x d
    features: list
    basket: np.ndarray       # raw avg basket value (cost input)
    split: np.ndarray        # "train" / "validation" / "test"
    mu0: np.ndarray          # real control-arm purchase model, in (0, 1)
    L: np.ndarray            # real linear DR score (unstandardised)

    def col(self, name):
        return self.X[:, self.features.index(name)]

    @classmethod
    def from_frame(cls, df: pd.DataFrame, features):
        return cls(X=df[features].to_numpy(float), features=list(features), basket=df["basket"].to_numpy(float),
                   split=df["split"].to_numpy(), mu0=df["mu0"].to_numpy(float), L=df["L"].to_numpy(float))


def standardise(v):
    v = np.asarray(v, float)
    sd = v.std()
    if not sd > 0:
        raise ValueError("cannot standardise a constant")
    return (v - v.mean()) / sd


def residualise(v, X):
    """Remove the least-squares projection of v on [1, X] (pool-wide)."""
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ coef


def nonlinear_component(pool: Pool, kind: str, q: float = 0.3):
    z = lambda name: standardise(pool.col(name))
    if kind == "other":
        raw = np.tanh(2 * z("card_tenure_days")) * (z("age") > 0)
    elif kind == "cost":
        raw = np.tanh(2 * z("avg_basket_value")) * (z("recency_days") < 0)
    elif kind == "cutoff":
        Ls = standardise(pool.L)
        cut = np.quantile(Ls, 1 - q)                 # budget cutoff of L at homogeneous cost
        raw = np.exp(-0.5 * ((Ls - cut) / 0.3) ** 2) * np.tanh(2 * z("recency_days"))
    else:
        raise ValueError(kind)
    return standardise(residualise(raw, pool.X))


def true_effect(pool: Pool, rho: float, kind: str, scale: float):
    """tau(x) before clipping; scale is the SD of the heterogeneity term."""
    L = standardise(pool.L)
    het = np.sqrt(1 - rho) * L
    if rho > 0:
        het = het + np.sqrt(rho) * nonlinear_component(pool, kind)
    return TAU_BAR + scale * het


def clip_effect(mu0, tau):
    """Ground-truth effect after keeping mu0 + tau inside CLIP."""
    return np.clip(mu0 + tau, *CLIP) - mu0


def segment_design(pool: Pool):
    """One-hot cells of recency x basket tertiles (9 cells), first cell dropped."""
    def tert(v):
        return np.searchsorted(np.quantile(v, [1 / 3, 2 / 3]), v, side="right")
    cell = 3 * tert(pool.col("recency_days")) + tert(pool.col("avg_basket_value"))
    D = np.zeros((len(cell), 8))
    for j in range(1, 9):
        D[cell == j, j - 1] = 1.0
    return D, cell


def costs(pool: Pool, structure: str, tau=None, nu=0.5):
    """Normalised (pool mean 1) hypothetical cost scenarios."""
    h = np.maximum(pool.basket, np.quantile(pool.basket, 0.01))
    if structure == "homogeneous":
        c = np.ones(len(h))
    elif structure == "basket":
        c = h
    elif structure == "tiers":
        tier = np.searchsorted(np.quantile(h, [1 / 3, 2 / 3]), h, side="right")
        c = np.asarray(TIER_COSTS)[tier]
    elif structure in ("effect_pos", "effect_neg"):
        if tau is None:
            raise ValueError("effect-correlated costs need tau")
        c = np.exp((nu if structure == "effect_pos" else -nu) * standardise(tau))
    else:
        raise ValueError(structure)
    return c / c.mean()


def draw_outcomes(rng, mu0, tau_clipped):
    a = rng.binomial(1, 0.5, len(mu0))
    y = rng.binomial(1, mu0 + a * tau_clipped)
    return a, y
