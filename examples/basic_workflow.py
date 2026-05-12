from __future__ import annotations

import numpy as np

from doebayesopt import CostAwareDOptimalDesign, CostAwareGPSampler, ProtocolSpace, UtilityScorer

# Generate the first 96-well optimization-only DOE.
space = ProtocolSpace(random_state=123)
pool = space.sample(100_000, method="sobol")
first96 = CostAwareDOptimalDesign(n_select=96, random_state=123).fit_select(pool)
first96.to_csv("first_96_design.csv", index=False)

# -------------------------------------------------------------------------
# In real use, run the first96 plate and add observed outcomes.
# This simulation block is only for testing the software workflow.
# -------------------------------------------------------------------------
rng = np.random.default_rng(1)
observed = first96.copy()
observed["yield_ng"] = (
    100
    + 40 * np.log1p(observed["r_bead"])
    + 15 * observed["c_NaCl_M"]
    - 0.05 * observed["t_dry_s"]
    + rng.normal(0, 10, len(observed))
).clip(0)
observed["delta_ct"] = (2.5 - 0.4 * observed["n_wash"] + rng.normal(0, 0.25, len(observed))).clip(0)
observed["failed"] = 0
observed["impurity_score"] = (1.5 - 0.2 * observed["n_wash"] + rng.normal(0, 0.1, len(observed))).clip(0)
observed["utility"] = UtilityScorer().score(observed)
observed.to_csv("first_96_with_simulated_outcomes.csv", index=False)

# Generate the next 96-sample BO optimization round.
new_pool = space.sample(100_000, method="sobol")
next96 = CostAwareGPSampler(batch_size=96, n_exploratory=3).fit_select(observed, new_pool)
next96.to_csv("next_96_batch.csv", index=False)
print(next96.head())
