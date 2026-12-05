# Simulation design v2: frozen before the full run (5 Dec 2026)

This file fixes the design, the endpoints and the analysis of the simulation study
*before* the full run. Its git commit timestamp precedes every result file in
`results/simulation/raw/`. The pilot (1 replicate per cell, 5 Dec 2026) was used
only to check the code and measure runtime. Its results are discarded and
regenerated; three design defects it exposed were fixed first (see the end).

Supervisor guidance (5 Dec 2026) that shaped this design: simulation is the primary
evidence, X5 is a supplementary application, null results are acceptable; evaluate
smooth AND hard deployment; vary cost structures as hypothetical scenarios; include
Frauen et al. and gamma = 1 as comparators.

## Data-generating process (`src/thesis/simulation/dgp.py`)

- Covariates, splits and basket values: the real processed X5 data. Baseline
  purchase probability mu0 and the linear index L: fitted on real *training*
  outcomes only (`prepare.py`).
- True effect: tau = 0.031 + s [sqrt(1 - rho) L_std + sqrt(rho) N_perp], with
  s = 0.02. N_perp is residualised on [1, X] over the pool, so rho is exactly the
  heterogeneity share that a linear score cannot represent. Clipped so that
  mu0 + tau stays in [0.005, 0.995]; the clipped share is reported.
- Outcomes: A ~ Bernoulli(1/2), Y ~ Bernoulli(mu0 + A tau). Evaluation uses the true
  tau on the 30% test cohort, so there is no DR noise in the endpoints.

## Factors

| Factor | Levels |
|---|---|
| Misspecification | rho = 0 (positive control); rho = 0.5 and 0.8, nonlinear part unrelated to cost; rho = 0.5 concentrated at the budget cutoff |
| Score class | linear (continuous scores); segment (9 recency x basket cells, mass ties) |
| Training size | n = 20,000 and 100,000 (validation 0.4 n) |
| Cost structure | homogeneous; basket-proportional; 3 tiers; correlated with tau (+); correlated with tau (-) |

That gives 16 outcome cells x 5 cost structures. Budget q = 0.3, **20 replicates**,
seed 20261205.

## Arms, selection and deployment

B0 random, B1 cost-only, Arm 1 predictive mu1, Arm 2 ridge DR-CATE (penalty by GCV),
Arm 2b ridge with the penalty chosen on validation policy value, Arm 3 budget
PT-CATE (gamma in {0, .2, .4, .8, .9, .98}), Arm 3b gamma = 1, Arm 4 Frauen et al.
+ the same allocator (gamma in {0, .2, .4, .8, .9, .98}). References: the
unrestricted oracle A_b(tau), and the in-class headroom (gamma = 1 trained on the
true tau; its PEHE is not reported because its score scale is arbitrary).

Each arm's setting (gamma, kappa in {.02, .05}, alpha) is chosen by validation
smooth DR value. The chosen setting is evaluated with smooth AND hard deployment.
Every candidate setting is also evaluated (`selected` flags the chosen one).
T = kappa * IQR(T-learner / c) on train, delta = 5T.

## Endpoints and analysis

**Primary.** For each outcome cell and each deployment mode: the mean over
replicates and cost structures of V(Arm 3) - V(Arm 2), true value per 1,000
customers, with a 95% t-interval over the 20 replicates. That is 16 x 2 = 32
contrasts, Holm-adjusted at 5%.

**Secondary** (descriptive, with intervals, no significance claims):
1. Share of the in-class headroom recovered: [V(Arm 3) - V(Arm 2)] / [V(headroom) - V(Arm 2)].
2. Arm 3 vs Arm 2b (regularisation effect), vs Arm 3b (does the CATE loss add value?)
   and vs Arm 4 (budget-aware vs generic targeting).
3. Hard - smooth deployment gap, by score class and cost structure: when is the
   tie instability practically relevant?
4. Value-vs-gamma curves per cell (all candidates).
5. Results per cost structure; PEHE; spend; the clipped share; non-converged fits.

Hypotheses (from the theory, stated in advance):
- H1: no Arm 3 gain at rho = 0.
- H2: Arm 3 >= Arm 2 grows with rho and is largest for the cutoff cell.
- H3: the hard-smooth gap is larger for the segment class than for the linear class.
- H4: Arm 3 > Arm 3b at n = 20,000; the gap shrinks at 100,000.
- H5: Arm 3 >= Arm 4 under a binding budget.

## Fixes made after the pilot (before any result was used)

1. Arm 3's gamma grid now includes 0, so it can fall back to plain CATE; it
   excluded 0 in the pilot.
2. Arm 4's epochs are scaled so the number of optimiser steps equals the
   n = 100,000 level. At n = 20,000 its gamma = 0 fit had not converged
   (PEHE 78.7e-4 vs 8.1e-4 at 100k).
3. The headroom PEHE is blanked: at gamma = 1 the score scale is arbitrary.
