from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

try:
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood
    BOTORCH_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency guard
    torch = None
    SingleTaskGP = object
    fit_gpytorch_mll = None
    Standardize = None
    ExactMarginalLogLikelihood = None
    BOTORCH_AVAILABLE = False

from .features import make_96_well_positions, protocol_signature
from .project import DOEProject, GenericCandidateGenerator
from .utility import expected_outcomes_dataframe


def _level_key(value) -> str:
    """Stable key for hard-to-change levels."""
    try:
        f = float(value)
        if np.isfinite(f):
            return f"{f:.12g}"
    except Exception:
        pass
    return str(value)


def _setup_increment_arrays(project: DOEProject, current_levels: dict[str, set[str]], block: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return valid mask, setup cost increment, and setup time increment for candidate rows.

    A setup increment is charged only when a candidate introduces a hard-to-change
    level not already present in the partially built batch. `max_unique_per_batch`
    is enforced as a hard constraint.
    """
    n = len(block)
    valid = np.ones(n, dtype=bool)
    add_cost = np.zeros(n, dtype=float)
    add_time = np.zeros(n, dtype=float)
    for p in project.hard_to_change_parameters:
        if p.name not in block:
            continue
        existing = current_levels.get(p.name, set())
        vals = block[p.name].map(_level_key).to_numpy(object)
        is_new = np.array([v not in existing for v in vals], dtype=bool)
        if p.max_unique_per_batch is not None:
            valid &= np.array([len(existing | {v}) <= int(p.max_unique_per_batch) for v in vals], dtype=bool)
        add_cost += is_new.astype(float) * float(p.setup_cost)
        add_time += is_new.astype(float) * float(p.setup_time)
    return valid, add_cost, add_time


def _add_selected_level(project: DOEProject, current_levels: dict[str, set[str]], row: pd.Series) -> None:
    for p in project.hard_to_change_parameters:
        if p.name in row:
            current_levels.setdefault(p.name, set()).add(_level_key(row[p.name]))


def _operational_penalty(project: DOEProject, setup_cost: np.ndarray, setup_time: np.ndarray) -> np.ndarray:
    """Convert setup burden to a positive penalty for candidate scoring.

    `setup_time_cost_per_min` can be placed in project.metadata if the user wants
    minutes converted to money-like cost units. Default is 1.0 to make hard-to-
    change time matter even when no dollar conversion is supplied.
    """
    time_cost = float(getattr(project, "metadata", {}).get("setup_time_cost_per_min", 1.0))
    return setup_cost + time_cost * setup_time


def make_project_pipeline(project: DOEProject, degree: int = 1) -> Pipeline:
    numeric = project.numeric_parameter_names
    categorical = project.categorical_parameter_names
    transformers = []
    if numeric:
        transformers.append(("num", StandardScaler(), numeric))
    if categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    pre = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)
    if degree > 1:
        return Pipeline([("pre", pre), ("poly", PolynomialFeatures(degree=degree, include_bias=True))])
    return Pipeline([("pre", pre)])


@dataclass
class GenericCostAwareDOptimalDesign(BaseEstimator):
    """Project-driven cost-aware compound D/I-optimal design.

    The greedy design is sequential because the information matrix changes after
    each selected protocol. Candidate scoring within each greedy step is
    vectorized with NumPy linear algebra rather than looping over candidates.

    max_candidates_per_iteration limits how many available candidates are scored
    per greedy step. Set it to None to score all available candidates.
    """

    project: DOEProject
    n_select: int | None = None
    lambda_D: float = 0.55
    alpha_cost: float = 0.75
    ridge: float = 1e-5
    max_total_cost: float | None = None
    random_state: int = 123
    degree: int = 2
    max_candidates_per_iteration: int | None = 50_000
    pipeline: Pipeline | None = None

    def __post_init__(self):
        self.project.validate()
        if self.n_select is None:
            self.n_select = self.project.batch_size
        if self.pipeline is None:
            self.pipeline = make_project_pipeline(self.project, degree=self.degree)

    def fit(self, candidates: pd.DataFrame, y=None):
        self.candidates_ = candidates.copy().reset_index(drop=True)
        X = self.pipeline.fit_transform(self.candidates_)
        if hasattr(X, "toarray"):
            X = X.toarray()
        self.X_ = np.asarray(X, dtype=float)
        return self

    def select(self) -> pd.DataFrame:
        if not hasattr(self, "X_"):
            raise RuntimeError("Call fit() before select().")
        rng = np.random.default_rng(self.random_state)
        cand = self.candidates_.copy().reset_index(drop=True)
        X = np.asarray(self.X_, dtype=float)
        n, p = X.shape
        if self.n_select > n:
            raise ValueError("n_select exceeds candidate count.")

        # Approximate integrated variance reduction with a reference moment matrix:
        # mean_r [(x_ref^T A^{-1} x)^2] = x^T A^{-1} (Xref^T Xref / n_ref) A^{-1} x.
        # This avoids an expensive candidate loop and avoids forming huge matrices.
        Xref = X[rng.choice(n, size=min(n, 5000), replace=False)] if n > 5000 else X
        Mref = (Xref.T @ Xref) / max(1, Xref.shape[0])

        Ainv = np.eye(p) / self.ridge
        costs = np.maximum(
            pd.to_numeric(cand["estimated_total_cost"], errors="coerce").fillna(1).to_numpy(float),
            1e-8,
        )
        available = np.ones(n, dtype=bool)
        selected: list[int] = []
        selected_cost = 0.0
        selected_levels: dict[str, set[str]] = {}

        for _ in range(int(self.n_select)):
            idxs = np.flatnonzero(available)
            if self.max_candidates_per_iteration is not None and len(idxs) > self.max_candidates_per_iteration:
                idxs = rng.choice(idxs, size=int(self.max_candidates_per_iteration), replace=False)

            Xc = X[idxs]
            Ac = Xc @ Ainv
            denom = 1.0 + np.einsum("ij,ij->i", Ac, Xc)
            valid = denom > 1e-12
            setup_valid, setup_add_cost, setup_add_time = _setup_increment_arrays(
                self.project, selected_levels, cand.iloc[idxs]
            )
            valid &= setup_valid
            incremental_penalty = _operational_penalty(self.project, setup_add_cost, setup_add_time)
            scoring_cost = costs[idxs] + incremental_penalty

            if self.max_total_cost is not None:
                valid &= (selected_cost + scoring_cost) <= self.max_total_cost

            if not np.any(valid):
                warnings.warn("No feasible additional design point found.")
                break

            d_gain = np.full(len(idxs), -np.inf, dtype=float)
            d_gain[valid] = np.log(denom[valid])

            if self.lambda_D < 1.0:
                S = Ainv @ Mref @ Ainv
                i_num = np.einsum("ij,ij->i", Xc @ S, Xc)
                i_gain = np.zeros(len(idxs), dtype=float)
                i_gain[valid] = i_num[valid] / denom[valid]
            else:
                i_gain = np.zeros(len(idxs), dtype=float)

            score = (self.lambda_D * d_gain + (1.0 - self.lambda_D) * i_gain) / (
                np.maximum(scoring_cost, 1e-8) ** self.alpha_cost
            )
            score[~valid] = -np.inf
            best_local = int(np.argmax(score))
            if not np.isfinite(score[best_local]):
                warnings.warn("No feasible additional design point found.")
                break

            best_idx = int(idxs[best_local])
            x = X[best_idx]
            Ainv_x = Ainv @ x
            denom_best = 1.0 + x @ Ainv_x
            Ainv -= np.outer(Ainv_x, Ainv_x) / denom_best
            Ainv = 0.5 * (Ainv + Ainv.T)  # reduce round-off drift

            selected.append(best_idx)
            selected_cost += float(scoring_cost[best_local])
            _add_selected_level(self.project, selected_levels, cand.loc[best_idx])
            available[best_idx] = False

        out = cand.loc[selected].copy().reset_index(drop=True)
        out["batch_id"] = 0
        out["generation"] = 0
        out["sample"] = np.arange(len(out))
        out["batch_role"] = "initial_DOE_candidate"
        out["well"] = make_96_well_positions(len(out), rng=rng)
        out = GenericCandidateGenerator(self.project).add_batch_cost_time(out)
        out = pd.concat([out, expected_outcomes_dataframe(self.project, out)], axis=1)
        self.design_ = out
        return out

    def fit_select(self, candidates: pd.DataFrame) -> pd.DataFrame:
        return self.fit(candidates).select()


@dataclass
class GenericBotorchGPSurrogate(BaseEstimator):
    """Gaussian-process surrogate for project tables.

    Uses BoTorch when available. If BoTorch/gpytorch are not installed, falls
    back to sklearn's GaussianProcessRegressor so validation scripts and small
    local examples still run. The fallback is intended for testing and small
    datasets; BoTorch remains preferred for production BO.
    """

    project: DOEProject
    device: str = "cpu"
    dtype: object = None
    pipeline: Pipeline | None = None
    backend: str = "auto"  # "auto", "botorch", or "sklearn"
    random_state: int = 123

    def __post_init__(self):
        self.project.validate()
        if self.pipeline is None:
            self.pipeline = make_project_pipeline(self.project, degree=1)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        Xtr = self.pipeline.fit_transform(X)
        if hasattr(Xtr, "toarray"):
            Xtr = Xtr.toarray()
        Xtr = np.asarray(Xtr, dtype=float)
        yarr = np.asarray(y, dtype=float).reshape(-1, 1)

        use_botorch = self.backend == "botorch" or (self.backend == "auto" and BOTORCH_AVAILABLE)
        if use_botorch:
            if not BOTORCH_AVAILABLE:
                raise ImportError("BoTorch/gpytorch/torch are required when backend='botorch'.")
            if self.dtype is None:
                self.dtype = torch.double
            Xt = torch.tensor(Xtr, dtype=self.dtype, device=self.device)
            Yt = torch.tensor(yarr, dtype=self.dtype, device=self.device)
            self.model_ = SingleTaskGP(Xt, Yt, outcome_transform=Standardize(m=1))
            mll = ExactMarginalLogLikelihood(self.model_.likelihood, self.model_)
            fit_gpytorch_mll(mll)
            self.backend_ = "botorch"
        else:
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(nu=2.5) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-8, 1e1))
            self.model_ = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=self.random_state)
            self.model_.fit(Xtr, yarr.ravel())
            self.backend_ = "sklearn"
        return self

    def transformed_features(self, X: pd.DataFrame) -> np.ndarray:
        Xtr = self.pipeline.transform(X)
        if hasattr(Xtr, "toarray"):
            Xtr = Xtr.toarray()
        return np.asarray(Xtr, dtype=float)

    def predict(self, X: pd.DataFrame, return_std: bool = True):
        if not hasattr(self, "model_"):
            raise RuntimeError("Model is not fitted.")
        Xtr = self.transformed_features(X)
        if getattr(self, "backend_", None) == "botorch":
            Xt = torch.tensor(Xtr, dtype=self.dtype, device=self.device)
            self.model_.eval()
            with torch.no_grad():
                post = self.model_.posterior(Xt)
                mean = post.mean.squeeze(-1).cpu().numpy()
                std = post.variance.squeeze(-1).clamp_min(1e-12).sqrt().cpu().numpy()
            return (mean, std) if return_std else mean
        mean, std = self.model_.predict(Xtr, return_std=True)
        return (mean, np.maximum(std, 1e-12)) if return_std else mean


def expected_improvement(mean: np.ndarray, std: np.ndarray, best_f: float, xi: float = 0.0) -> np.ndarray:
    std = np.maximum(std, 1e-12)
    imp = mean - best_f - xi
    z = imp / std
    return imp * stats.norm.cdf(z) + std * stats.norm.pdf(z)


@dataclass
class GenericCostAwareGPSampler(BaseEstimator):
    """Project-driven cost-aware GP Bayesian optimization sampler."""

    project: DOEProject
    batch_size: int | None = None
    n_exploratory: int | None = None
    alpha_cost: float = 0.75
    xi: float = 0.01
    min_feature_distance: float = 0.05
    random_state: int = 456
    surrogate: GenericBotorchGPSurrogate | None = None

    def __post_init__(self):
        if self.batch_size is None:
            self.batch_size = self.project.batch_size
        if self.n_exploratory is None:
            self.n_exploratory = self.project.n_exploratory
        if self.surrogate is None:
            self.surrogate = GenericBotorchGPSurrogate(self.project)

    def fit(self, observed: pd.DataFrame, utility_col: str = "utility"):
        train = observed.dropna(subset=[utility_col]).copy()
        if len(train) < 5:
            raise ValueError("Need at least five observed candidate protocols to fit GP.")
        self.train_ = train
        self.utility_col_ = utility_col
        self.surrogate.fit(train, train[utility_col])
        return self

    def select(self, candidate_pool: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "train_"):
            raise RuntimeError("Call fit() first.")
        rng = np.random.default_rng(self.random_state)
        pool = candidate_pool.copy().reset_index(drop=True)
        tested = set(protocol_signature(self.train_, columns=self.project.parameter_names))
        pool = pool.loc[~protocol_signature(pool, columns=self.project.parameter_names).isin(tested)].reset_index(drop=True)
        if len(pool) < int(self.batch_size):
            raise ValueError("Not enough untested candidates in candidate_pool.")
        mean, std = self.surrogate.predict(pool, return_std=True)
        Xpool = self.surrogate.transformed_features(pool)
        best = float(self.train_[self.utility_col_].max())
        ei = expected_improvement(mean, std, best_f=best, xi=self.xi)
        cost = np.maximum(pd.to_numeric(pool["estimated_total_cost"], errors="coerce").fillna(1).to_numpy(float), 1e-8)
        acq = ei / (cost ** self.alpha_cost)
        explore = std / (cost ** (0.5 * self.alpha_cost))
        selected, available = [], np.ones(len(pool), dtype=bool)
        selected_levels: dict[str, set[str]] = {}

        def greedy(score, n_pick, use_distance=True):
            nonlocal available
            for _ in range(n_pick):
                s = score.copy()
                idxs = np.flatnonzero(available)
                if len(idxs) == 0:
                    break
                setup_valid, setup_add_cost, setup_add_time = _setup_increment_arrays(
                    self.project, selected_levels, pool.iloc[idxs]
                )
                s[~available] = -np.inf
                if len(idxs):
                    penalty = _operational_penalty(self.project, setup_add_cost, setup_add_time)
                    s[idxs] = s[idxs] / (np.maximum(1.0 + penalty, 1e-8) ** self.alpha_cost)
                    s[idxs[~setup_valid]] = -np.inf
                idx = int(np.argmax(s))
                if not np.isfinite(s[idx]):
                    break
                selected.append(idx)
                _add_selected_level(self.project, selected_levels, pool.loc[idx])
                available[idx] = False
                if use_distance and self.min_feature_distance > 0:
                    dist = np.linalg.norm(Xpool - Xpool[idx], axis=1)
                    available[dist < self.min_feature_distance] = False

        n_exp = max(0, min(int(self.n_exploratory), int(self.batch_size)))
        n_bo = int(self.batch_size) - n_exp
        greedy(acq, n_bo)
        greedy(explore, int(self.batch_size) - len(selected))
        if len(selected) < int(self.batch_size):
            s = acq.copy(); s[selected] = -np.inf
            for idx in np.argsort(s)[::-1]:
                if len(selected) >= int(self.batch_size):
                    break
                idx = int(idx)
                if idx in selected:
                    continue
                setup_valid, _, _ = _setup_increment_arrays(self.project, selected_levels, pool.iloc[[idx]])
                if not bool(setup_valid[0]):
                    continue
                selected.append(idx)
                _add_selected_level(self.project, selected_levels, pool.loc[idx])
        sel = selected[: int(self.batch_size)]
        out = pool.loc[sel].copy().reset_index(drop=True)
        out["batch_role"] = "BO_candidate"
        if n_exp:
            out.loc[max(0, n_bo):, "batch_role"] = "exploratory_candidate"
        generation = int(self.train_.get("generation", pd.Series([0])).max()) + 1
        out["generation"] = generation
        out["batch_id"] = generation
        out["sample"] = np.arange(len(out))
        out["posterior_mean_utility"] = mean[sel]
        out["posterior_std_utility"] = std[sel]
        out["EI"] = ei[sel]
        out["cost_aware_acquisition"] = acq[sel]
        out["well"] = make_96_well_positions(len(out), rng=rng)
        out = GenericCandidateGenerator(self.project).add_batch_cost_time(out)
        out = pd.concat([out, expected_outcomes_dataframe(self.project, out)], axis=1)
        self.selection_ = out
        return out

    def fit_select(self, observed: pd.DataFrame, candidate_pool: pd.DataFrame, utility_col: str = "utility") -> pd.DataFrame:
        return self.fit(observed, utility_col=utility_col).select(candidate_pool)
