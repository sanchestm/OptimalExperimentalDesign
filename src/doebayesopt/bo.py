from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator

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

from .features import make_96_well_positions, make_main_effects_pipeline, protocol_signature


def expected_improvement(mean: np.ndarray, std: np.ndarray, best_f: float, xi: float = 0.0) -> np.ndarray:
    """Closed-form expected improvement for marginal normal posteriors."""
    std = np.maximum(std, 1e-12)
    imp = mean - best_f - xi
    z = imp / std
    return imp * stats.norm.cdf(z) + std * stats.norm.pdf(z)


@dataclass
class BotorchGPSurrogate(BaseEstimator):
    """BoTorch SingleTaskGP fitted on sklearn-transformed protocol features."""

    pipeline: object = field(default_factory=make_main_effects_pipeline)
    device: str = "cpu"
    dtype: object = None
    n_restarts_optimizer: int = 5

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        if not BOTORCH_AVAILABLE:
            raise ImportError("BoTorch/gpytorch/torch are required for BotorchGPSurrogate. Install doebayesopt with BoTorch dependencies.")
        if self.dtype is None:
            self.dtype = torch.double
        Xtr = self.pipeline.fit_transform(X)
        if hasattr(Xtr, "toarray"):
            Xtr = Xtr.toarray()
        Xtr = np.asarray(Xtr, dtype=float)
        yarr = np.asarray(y, dtype=float).reshape(-1, 1)

        Xt = torch.tensor(Xtr, dtype=self.dtype, device=self.device)
        Yt = torch.tensor(yarr, dtype=self.dtype, device=self.device)
        self.model_ = SingleTaskGP(Xt, Yt, outcome_transform=Standardize(m=1))
        mll = ExactMarginalLogLikelihood(self.model_.likelihood, self.model_)
        fit_gpytorch_mll(mll)
        return self

    def transformed_features(self, X: pd.DataFrame) -> np.ndarray:
        Xtr = self.pipeline.transform(X)
        if hasattr(Xtr, "toarray"):
            Xtr = Xtr.toarray()
        return np.asarray(Xtr, dtype=float)

    def predict(self, X: pd.DataFrame, return_std: bool = True):
        if not hasattr(self, "model_"):
            raise RuntimeError("Surrogate is not fitted.")
        Xtr = self.transformed_features(X)
        Xt = torch.tensor(Xtr, dtype=self.dtype, device=self.device)
        self.model_.eval()
        with torch.no_grad():
            post = self.model_.posterior(Xt)
            mean = post.mean.squeeze(-1).cpu().numpy()
            std = post.variance.squeeze(-1).clamp_min(1e-12).sqrt().cpu().numpy()
        if return_std:
            return mean, std
        return mean


@dataclass
class CostAwareGPSampler(BaseEstimator):
    """
    Select next 96-sample optimization round using a BoTorch GP.

    Current design:
        - BO candidates: 92-94
        - exploratory points: 2-4
        - no technical replicates
        - no Agencourt controls
        - no negative controls
    """

    batch_size: int = 96
    n_exploratory: int = 3
    alpha_cost: float = 0.75
    xi: float = 0.01
    min_feature_distance: float = 0.05
    random_state: int = 456
    surrogate: BotorchGPSurrogate = field(default_factory=BotorchGPSurrogate)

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
            raise RuntimeError("Call fit() before select(), or use fit_select().")
        rng = np.random.default_rng(self.random_state)
        pool = candidate_pool.copy().reset_index(drop=True)
        tested = set(protocol_signature(self.train_))
        pool = pool.loc[~protocol_signature(pool).isin(tested)].reset_index(drop=True)
        if len(pool) < self.batch_size:
            raise ValueError("Not enough untested candidates in candidate_pool.")

        mean, std = self.surrogate.predict(pool, return_std=True)
        Xpool = self.surrogate.transformed_features(pool)
        best = float(self.train_[self.utility_col_].max())
        ei = expected_improvement(mean, std, best_f=best, xi=self.xi)
        cost = np.maximum(pool["estimated_total_cost"].to_numpy(float), 1e-8)
        acq = ei / (cost**self.alpha_cost)
        explore = std / (cost ** (0.5 * self.alpha_cost))

        selected: list[int] = []
        available = np.ones(len(pool), dtype=bool)

        def greedy(score: np.ndarray, n_pick: int, use_distance: bool = True):
            nonlocal selected, available
            for _ in range(n_pick):
                score2 = score.copy()
                score2[~available] = -np.inf
                idx = int(np.argmax(score2))
                if not np.isfinite(score2[idx]):
                    break
                selected.append(idx)
                available[idx] = False
                if use_distance and self.min_feature_distance > 0:
                    dist = np.linalg.norm(Xpool - Xpool[idx], axis=1)
                    available[dist < self.min_feature_distance] = False

        n_exp = max(0, min(int(self.n_exploratory), self.batch_size))
        n_bo = self.batch_size - n_exp
        greedy(acq, n_bo, use_distance=True)
        greedy(explore, self.batch_size - len(selected), use_distance=True)

        if len(selected) < self.batch_size:
            score2 = acq.copy()
            score2[selected] = -np.inf
            for idx in np.argsort(score2)[::-1]:
                if len(selected) >= self.batch_size:
                    break
                if int(idx) not in selected:
                    selected.append(int(idx))

        sel = selected[: self.batch_size]
        out = pool.loc[sel].copy().reset_index(drop=True)
        out["batch_role"] = "BO_candidate"
        if n_exp > 0:
            out.loc[max(0, n_bo) :, "batch_role"] = "exploratory_candidate"
        out["posterior_mean_utility"] = mean[sel]
        out["posterior_std_utility"] = std[sel]
        out["EI"] = ei[sel]
        out["cost_aware_acquisition"] = acq[sel]
        out["well"] = make_96_well_positions(len(out), rng=rng)
        self.selection_ = out
        return out

    def fit_select(
        self, observed: pd.DataFrame, candidate_pool: pd.DataFrame, utility_col: str = "utility"
    ) -> pd.DataFrame:
        return self.fit(observed, utility_col=utility_col).select(candidate_pool)
