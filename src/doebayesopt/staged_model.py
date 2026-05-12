from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import numpy as np
import pandas as pd
from scipy import optimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import make_main_effects_pipeline


@dataclass
class StagedLatentLinearModel(BaseEstimator, RegressorMixin):
    """
    Interpretable staged latent-state regression.

    It uses sklearn preprocessing pipelines rather than hand-coded scaling and
    one-hot encoding.

    z_i ~ N(mu_L(x_i^L), Sigma_L)
    g_j(E[y_ij | z_i, x_i^E]) = alpha_j + b_j'z_i + c_j'x_i^E + z_i'M_j x_i^E

    The latent dimensions are not uniquely identifiable without intermediate
    readouts or constraints; use this model for interpretability and diagnostics,
    not as the main BO engine.
    """

    z_dim: int = 3
    ridge: float = 1e-2
    maxiter: int = 5000
    random_state: int = 1
    protocol_pipeline: Pipeline = field(default_factory=make_main_effects_pipeline)
    y_scaler: StandardScaler = field(default_factory=StandardScaler)

    def fit(self, X: pd.DataFrame, y: pd.DataFrame | np.ndarray):
        if isinstance(y, pd.DataFrame):
            self.outcome_columns_ = y.columns.tolist()
            Y = y.to_numpy(float)
        else:
            self.outcome_columns_ = [f"y{i}" for i in range(np.asarray(y).shape[1])]
            Y = np.asarray(y, dtype=float)

        ok = ~np.isnan(Y).any(axis=1)
        Xok = X.loc[ok].copy() if isinstance(X, pd.DataFrame) else X[ok]
        Yok = Y[ok]
        if len(Yok) < 10:
            raise ValueError("Need at least ~10 complete rows to fit staged model.")

        # Use the same protocol feature representation for lysis/extraction initially.
        # The latent layer learns a low-dimensional intermediate representation.
        P = self.protocol_pipeline.fit_transform(Xok)
        if hasattr(P, "toarray"):
            P = P.toarray()
        P = np.asarray(P, dtype=float)
        Ys = self.y_scaler.fit_transform(Yok)

        n, p, J = P.shape[0], P.shape[1], Ys.shape[1]
        self.n_features_transformed_ = p
        n_params = self.z_dim + p * self.z_dim + J + J * self.z_dim + J * p + J * self.z_dim * p
        rng = np.random.default_rng(self.random_state)
        theta0 = rng.normal(0, 0.03, size=n_params)

        def unpack(theta):
            idx = 0
            B0 = theta[idx : idx + self.z_dim]
            idx += self.z_dim
            BL = theta[idx : idx + p * self.z_dim].reshape(p, self.z_dim)
            idx += p * self.z_dim
            alpha = theta[idx : idx + J]
            idx += J
            bz = theta[idx : idx + J * self.z_dim].reshape(J, self.z_dim)
            idx += J * self.z_dim
            cE = theta[idx : idx + J * p].reshape(J, p)
            idx += J * p
            M = theta[idx : idx + J * self.z_dim * p].reshape(J, self.z_dim, p)
            return B0, BL, alpha, bz, cE, M

        def predict_scaled(theta):
            B0, BL, alpha, bz, cE, M = unpack(theta)
            Z = B0[None, :] + P @ BL
            pred = np.zeros((n, J))
            for j in range(J):
                bilinear = np.einsum("nz,ze,ne->n", Z, M[j], P)
                pred[:, j] = alpha[j] + Z @ bz[j] + P @ cE[j] + bilinear
            return pred, Z

        def loss(theta):
            pred, Z = predict_scaled(theta)
            return np.mean((Ys - pred) ** 2) + self.ridge * np.mean(theta**2) + 1e-3 * np.mean(Z**2)

        res = optimize.minimize(
            loss,
            theta0,
            method="L-BFGS-B",
            options={"maxiter": self.maxiter, "ftol": 1e-8},
        )
        self.params_ = res.x
        self.fit_result_ = res
        self._unpack_ = unpack
        if not res.success:
            warnings.warn(f"Staged model did not fully converge: {res.message}")
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "params_"):
            raise RuntimeError("Model is not fitted.")
        P = self.protocol_pipeline.transform(X)
        if hasattr(P, "toarray"):
            P = P.toarray()
        P = np.asarray(P, dtype=float)
        B0, BL, alpha, bz, cE, M = self._unpack_(self.params_)
        Z = B0[None, :] + P @ BL
        J = len(self.outcome_columns_)
        pred = np.zeros((P.shape[0], J))
        for j in range(J):
            pred[:, j] = alpha[j] + Z @ bz[j] + P @ cE[j] + np.einsum("nz,ze,ne->n", Z, M[j], P)
        pred = self.y_scaler.inverse_transform(pred)
        out = pd.DataFrame(pred, columns=[f"pred_{c}" for c in self.outcome_columns_], index=X.index)
        latent_names = ["latent_R_released_DNA", "latent_I_inhibitor_load", "latent_F_fragmentation_debris"]
        for k in range(self.z_dim):
            out[latent_names[k] if k < len(latent_names) else f"latent_z{k}"] = Z[:, k]
        return out
