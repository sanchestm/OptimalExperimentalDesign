from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from .features import make_96_well_positions, make_response_surface_pipeline


@dataclass
class CostAwareDOptimalDesign(BaseEstimator):
    """
    Greedy cost-aware compound D/I-optimal first-plate design.

    Uses sklearn Pipeline for feature construction:
        ColumnTransformer(StandardScaler + OneHotEncoder) -> PolynomialFeatures

    The design is optimization-only: selected rows are candidate protocols.
    """

    n_select: int = 96
    lambda_D: float = 0.55
    alpha_cost: float = 0.75
    ridge: float = 1e-5
    max_total_cost: float | None = None
    random_state: int = 123
    pipeline: object = field(default_factory=lambda: make_response_surface_pipeline(degree=2))

    def fit(self, candidates: pd.DataFrame, y=None):
        self.candidates_ = candidates.copy().reset_index(drop=True)
        self.X_ = self.pipeline.fit_transform(self.candidates_)
        if hasattr(self.X_, "toarray"):
            self.X_ = self.X_.toarray()
        self.X_ = np.asarray(self.X_, dtype=float)
        return self

    def select(self) -> pd.DataFrame:
        if not hasattr(self, "X_"):
            raise RuntimeError("Call fit() before select(), or use fit_select().")

        rng = np.random.default_rng(self.random_state)
        cand = self.candidates_.copy().reset_index(drop=True)
        X = self.X_
        n, p = X.shape
        if self.n_select > n:
            raise ValueError("n_select exceeds number of candidates.")

        if n > 5000:
            ref_idx = rng.choice(n, size=5000, replace=False)
            Xref = X[ref_idx]
        else:
            Xref = X

        Ainv = np.eye(p) / self.ridge
        available = np.ones(n, dtype=bool)
        selected: list[int] = []
        selected_cost = 0.0
        costs = np.maximum(cand["estimated_total_cost"].to_numpy(float), 1e-8)

        for _ in range(self.n_select):
            idxs = np.flatnonzero(available)
            if len(idxs) > 20_000:
                idxs = rng.choice(idxs, size=20_000, replace=False)

            best_idx = None
            best_score = -np.inf
            for idx in idxs:
                cst = costs[idx]
                if self.max_total_cost is not None and selected_cost + cst > self.max_total_cost:
                    continue
                x = X[idx]
                Ainv_x = Ainv @ x
                denom = 1.0 + x @ Ainv_x
                if denom <= 1e-12:
                    continue
                d_gain = np.log(denom)
                xref_gain = Xref @ Ainv_x
                i_gain = np.mean((xref_gain**2) / denom)
                score = (self.lambda_D * d_gain + (1 - self.lambda_D) * i_gain) / (
                    cst**self.alpha_cost
                )
                if score > best_score:
                    best_score = score
                    best_idx = idx

            if best_idx is None:
                warnings.warn("No additional feasible design point found under budget.")
                break

            x = X[best_idx]
            Ainv_x = Ainv @ x
            denom = 1.0 + x @ Ainv_x
            Ainv -= np.outer(Ainv_x, Ainv_x) / denom
            selected.append(best_idx)
            selected_cost += costs[best_idx]
            available[best_idx] = False

        design = cand.loc[selected].copy().reset_index(drop=True)
        design["batch_id"] = 0
        design["batch_role"] = "initial_DOE_candidate"
        design["well"] = make_96_well_positions(len(design), rng=rng)
        self.selected_indices_ = selected
        self.design_ = design
        return design

    def fit_select(self, candidates: pd.DataFrame) -> pd.DataFrame:
        return self.fit(candidates).select()
