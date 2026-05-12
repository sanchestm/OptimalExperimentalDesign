"""Model diagnostics, nonlinear surrogates, SHAP, and symbolic-style equations.

This module is intentionally separate from the BoTorch optimizer. It provides
post hoc model adequacy checks and nonlinear discovery tools:

- repeated cross-validation comparing staged/linear, spline, tree, boosting, NN,
  and sparse symbolic-style models;
- SHAP or permutation-importance explanations;
- simple model-disagreement scores for candidate pools.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable
import math
import warnings
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler

from .project import DOEProject


class SelectedInteractionFeatures(BaseEstimator, TransformerMixin):
    """Append selected pairwise interactions to an encoded feature matrix.

    The base matrix is produced by a fitted ColumnTransformer with feature names.
    A project parameter may produce one feature (`r_bead`) or several one-hot
    columns (`elution_buffer_EB`, `elution_buffer_Water`). For each selected
    pair, all feature products between the two parameter blocks are appended.
    """

    def __init__(self, feature_names: list[str] | None = None, interaction_terms: list[tuple[str, str]] | None = None):
        self.feature_names = feature_names
        self.interaction_terms = interaction_terms or []

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.n_features_in_ = X.shape[1]
        names = list(self.feature_names or [f"x{i}" for i in range(self.n_features_in_)])
        self.feature_names_ = names
        self.interaction_indices_: list[tuple[int, int, str]] = []
        for a, b in self.interaction_terms:
            ia = [i for i, n in enumerate(names) if n == a or n.startswith(f"{a}_")]
            ib = [i for i, n in enumerate(names) if n == b or n.startswith(f"{b}_")]
            for i in ia:
                for j in ib:
                    self.interaction_indices_.append((i, j, f"{names[i]}:{names[j]}"))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if not getattr(self, "interaction_indices_", None):
            return X
        extra = np.column_stack([X[:, i] * X[:, j] for i, j, _ in self.interaction_indices_])
        return np.column_stack([X, extra])

    def get_feature_names_out(self, input_features=None):
        base = list(getattr(self, "feature_names_", input_features if input_features is not None else []))
        return np.array(base + [name for _, _, name in getattr(self, "interaction_indices_", [])], dtype=object)


def _preprocessor(project: DOEProject, spline: bool = False) -> ColumnTransformer:
    numeric = project.numeric_parameter_names
    categorical = project.categorical_parameter_names
    transformers = []
    if numeric:
        if spline:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("spline", SplineTransformer(n_knots=4, degree=3, include_bias=False)),
                ("scale", StandardScaler()),
            ])
        else:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ])
        transformers.append(("num", num_pipe, numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, categorical))
    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def _feature_names_from_preprocessor(pre: ColumnTransformer) -> list[str]:
    try:
        return pre.get_feature_names_out().tolist()
    except Exception:
        return [f"x{i}" for i in range(getattr(pre, "n_features_in_", 0))]


class ProjectFeaturePipeline(BaseEstimator, TransformerMixin):
    """Project-aware preprocessing plus optional selected interactions."""

    def __init__(self, project: DOEProject, include_interactions: bool = True, spline: bool = False):
        self.project = project
        self.include_interactions = include_interactions
        self.spline = spline

    def fit(self, X: pd.DataFrame, y=None):
        self.pre_ = _preprocessor(self.project, spline=self.spline)
        Xt = self.pre_.fit_transform(X)
        if hasattr(Xt, "toarray"):
            Xt = Xt.toarray()
        names = _feature_names_from_preprocessor(self.pre_)
        terms = self.project.interaction_terms if self.include_interactions and not self.spline else []
        self.inter_ = SelectedInteractionFeatures(feature_names=names, interaction_terms=terms)
        self.inter_.fit(np.asarray(Xt, dtype=float))
        self.feature_names_ = self.inter_.get_feature_names_out().tolist()
        return self

    def transform(self, X: pd.DataFrame):
        Xt = self.pre_.transform(X)
        if hasattr(Xt, "toarray"):
            Xt = Xt.toarray()
        return self.inter_.transform(np.asarray(Xt, dtype=float))

    def get_feature_names_out(self, input_features=None):
        return np.array(getattr(self, "feature_names_", []), dtype=object)


class SparseSymbolicRegressor(BaseEstimator, RegressorMixin):
    """Sparse symbolic-style regression using a hand-curated feature library.

    This is not a full genetic-programming symbolic regression engine. It is a
    conservative, sklearn-native equation discovery layer. It builds a library of
    simple transformations and selected interactions, then uses LassoCV to choose
    a compact equation. The result is easy to explain and robust for small DOE
    datasets.
    """

    def __init__(self, project: DOEProject, cv: int = 5, random_state: int = 123, max_iter: int = 20_000):
        self.project = project
        self.cv = cv
        self.random_state = random_state
        self.max_iter = max_iter

    def _make_library(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        cols: dict[str, np.ndarray] = {}
        for p in self.project.parameters:
            if p.name not in X:
                continue
            if p.kind == "categorical":
                vals = list(p.values or sorted(X[p.name].dropna().astype(str).unique()))
                for val in vals:
                    cols[f"1[{p.name}={val}]"] = (X[p.name].astype(str) == str(val)).astype(float).to_numpy()
            else:
                x = pd.to_numeric(X[p.name], errors="coerce").to_numpy(dtype=float)
                med = np.nanmedian(x) if np.isfinite(x).any() else 0.0
                x = np.where(np.isfinite(x), x, med)
                if fit:
                    pass
                span = (float(p.high) - float(p.low)) if p.low is not None and p.high is not None else (np.nanstd(x) or 1.0)
                center = float(p.expected_optimal) if p.expected_optimal is not None and str(p.expected_optimal).replace('.', '', 1).replace('-', '', 1).isdigit() else np.nanmean(x)
                z = (x - center) / max(abs(span), 1e-8)
                cols[p.name] = z
                cols[f"{p.name}^2"] = z ** 2
                cols[f"sqrt_abs_{p.name}"] = np.sqrt(np.abs(z))
                cols[f"log1p_abs_{p.name}"] = np.log1p(np.abs(z))
        # Selected interactions only; avoid combinatorial explosion.
        for a, b in self.project.interaction_terms:
            if a in self.project.numeric_parameter_names and b in self.project.numeric_parameter_names:
                if a in X and b in X:
                    xa = pd.to_numeric(X[a], errors="coerce").fillna(pd.to_numeric(X[a], errors="coerce").median()).to_numpy(float)
                    xb = pd.to_numeric(X[b], errors="coerce").fillna(pd.to_numeric(X[b], errors="coerce").median()).to_numpy(float)
                    pa = next(p for p in self.project.parameters if p.name == a)
                    pb = next(p for p in self.project.parameters if p.name == b)
                    ca = float(pa.expected_optimal) if pa.expected_optimal is not None and isinstance(pa.expected_optimal, (int, float)) else np.nanmean(xa)
                    cb = float(pb.expected_optimal) if pb.expected_optimal is not None and isinstance(pb.expected_optimal, (int, float)) else np.nanmean(xb)
                    sa = max((float(pa.high) - float(pa.low)) if pa.low is not None and pa.high is not None else np.nanstd(xa), 1e-8)
                    sb = max((float(pb.high) - float(pb.low)) if pb.low is not None and pb.high is not None else np.nanstd(xb), 1e-8)
                    cols[f"{a}*{b}"] = ((xa - ca) / sa) * ((xb - cb) / sb)
        return pd.DataFrame(cols, index=X.index)

    def fit(self, X: pd.DataFrame, y):
        Phi = self._make_library(X, fit=True)
        self.feature_names_ = Phi.columns.tolist()
        self.model_ = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("lasso", LassoCV(cv=min(self.cv, max(2, len(Phi)//5)), random_state=self.random_state, max_iter=self.max_iter, n_jobs=None)),
        ])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model_.fit(Phi, np.asarray(y, dtype=float))
        return self

    def predict(self, X: pd.DataFrame):
        Phi = self._make_library(X, fit=False).reindex(columns=self.feature_names_, fill_value=0.0)
        return self.model_.predict(Phi)

    def coefficient_table(self, max_terms: int | None = None) -> pd.DataFrame:
        """Return selected symbolic-library terms on the original library scale."""
        if not hasattr(self, "model_"):
            raise RuntimeError("Model is not fitted.")
        lasso = self.model_.named_steps["lasso"]
        scale = self.model_.named_steps["scale"]
        coef_scaled = np.asarray(lasso.coef_, dtype=float)
        coef = coef_scaled / scale.scale_
        intercept = float(lasso.intercept_ - np.sum(coef_scaled * scale.mean_ / scale.scale_))
        rows = [{"term": "Intercept", "coefficient": intercept, "abs_coefficient": abs(intercept)}]
        for name, c in zip(self.feature_names_, coef):
            if abs(c) > 1e-10:
                rows.append({"term": name, "coefficient": float(c), "abs_coefficient": float(abs(c))})
        out = pd.DataFrame(rows)
        if len(out) > 1:
            intercept_row = out.iloc[[0]]
            terms = out.iloc[1:].sort_values("abs_coefficient", ascending=False)
            if max_terms is not None:
                terms = terms.head(max_terms)
            out = pd.concat([intercept_row, terms], ignore_index=True)
        return out

    def equation(self, max_terms: int = 12) -> str:
        if not hasattr(self, "model_"):
            return "Model is not fitted."
        table = self.coefficient_table(max_terms=max_terms)
        intercept = float(table.loc[table["term"] == "Intercept", "coefficient"].iloc[0]) if (table["term"] == "Intercept").any() else 0.0
        expr = f"{intercept:.4g}"
        for _, row in table[table["term"] != "Intercept"].iterrows():
            c = float(row["coefficient"])
            sign = "+" if c >= 0 else "-"
            expr += f" {sign} {abs(c):.4g}*{row['term']}"
        return expr


def make_model_zoo(project: DOEProject, random_state: int = 123) -> dict[str, BaseEstimator]:
    """Default models for adequacy testing."""
    return {
        "staged_linear_ridge": Pipeline([
            ("features", ProjectFeaturePipeline(project, include_interactions=True, spline=False)),
            ("model", RidgeCV(alphas=np.logspace(-4, 4, 17))),
        ]),
        "staged_spline_ridge": Pipeline([
            ("features", ProjectFeaturePipeline(project, include_interactions=False, spline=True)),
            ("model", RidgeCV(alphas=np.logspace(-4, 4, 17))),
        ]),
        "random_forest": Pipeline([
            ("features", ProjectFeaturePipeline(project, include_interactions=False, spline=False)),
            ("model", RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=random_state, n_jobs=-1)),
        ]),
        "extra_trees": Pipeline([
            ("features", ProjectFeaturePipeline(project, include_interactions=False, spline=False)),
            ("model", ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, random_state=random_state, n_jobs=-1)),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("features", ProjectFeaturePipeline(project, include_interactions=False, spline=False)),
            ("model", HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, l2_regularization=0.01, random_state=random_state)),
        ]),
        "small_mlp": Pipeline([
            ("features", ProjectFeaturePipeline(project, include_interactions=False, spline=False)),
            ("model", MLPRegressor(hidden_layer_sizes=(16, 8), alpha=1e-2, early_stopping=True, max_iter=1000, random_state=random_state)),
        ]),
        "sparse_symbolic": SparseSymbolicRegressor(project, random_state=random_state),
    }


def _safe_spearman(y_true, y_pred) -> float:
    try:
        r = spearmanr(y_true, y_pred, nan_policy="omit").correlation
        return float(0.0 if np.isnan(r) else r)
    except Exception:
        return 0.0


def _topk_recall(y_true, y_pred, k: int) -> float:
    if len(y_true) == 0:
        return np.nan
    k = max(1, min(int(k), len(y_true)))
    top_true = set(np.argsort(y_true)[-k:])
    top_pred = set(np.argsort(y_pred)[-k:])
    return len(top_true & top_pred) / k


@dataclass
class ModelDiagnostics:
    project: DOEProject
    models: dict[str, BaseEstimator] | None = None
    random_state: int = 123

    def __post_init__(self):
        if self.models is None:
            self.models = make_model_zoo(self.project, random_state=self.random_state)

    def compare_cv(
        self,
        df: pd.DataFrame,
        target_col: str = "utility",
        n_splits: int = 5,
        n_repeats: int = 10,
        group_col: str | None = None,
        top_k: int | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Repeated/grouped CV comparison.

        Returns
        -------
        summary, predictions
        """
        if target_col not in df:
            raise ValueError(f"target_col {target_col!r} is not in dataframe")
        data = df.dropna(subset=[target_col]).copy()
        if len(data) < max(8, n_splits):
            raise ValueError("Not enough non-missing target values for CV.")
        y = pd.to_numeric(data[target_col], errors="coerce").to_numpy(float)
        X = data[self.project.parameter_names].copy()
        if top_k is None:
            top_k = max(1, int(math.ceil(0.10 * len(data))))

        if group_col and group_col in data and data[group_col].nunique() >= 2:
            cv = GroupKFold(n_splits=min(n_splits, data[group_col].nunique()))
            splits = list(cv.split(X, y, groups=data[group_col]))
        else:
            cv = RepeatedKFold(n_splits=min(n_splits, len(data)), n_repeats=n_repeats, random_state=self.random_state)
            splits = list(cv.split(X, y))

        records = []
        pred_rows = []
        for model_name, model in self.models.items():
            for fold, (tr, te) in enumerate(splits):
                est = clone(model)
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        est.fit(X.iloc[tr], y[tr])
                    pred = np.asarray(est.predict(X.iloc[te]), dtype=float)
                    yt = y[te]
                    rmse = float(np.sqrt(mean_squared_error(yt, pred)))
                    mae = float(mean_absolute_error(yt, pred))
                    r2 = float(r2_score(yt, pred)) if len(np.unique(yt)) > 1 else np.nan
                    spear = _safe_spearman(yt, pred)
                    toprec = _topk_recall(yt, pred, min(top_k, len(te)))
                    records.append({
                        "model": model_name,
                        "fold": fold,
                        "n_train": len(tr),
                        "n_test": len(te),
                        "rmse": rmse,
                        "mae": mae,
                        "r2": r2,
                        "spearman": spear,
                        "top_k_recall": toprec,
                    })
                    for idx, yy, pp in zip(data.index[te], yt, pred):
                        pred_rows.append({"model": model_name, "fold": fold, "index": idx, "y_true": yy, "y_pred": pp})
                except Exception as exc:
                    records.append({"model": model_name, "fold": fold, "error": str(exc)})
        fold_df = pd.DataFrame(records)
        pred_df = pd.DataFrame(pred_rows)
        metrics = ["rmse", "mae", "r2", "spearman", "top_k_recall"]
        summary = (
            fold_df.dropna(subset=[m for m in metrics if m in fold_df], how="all")
            .groupby("model")[metrics]
            .agg(["mean", "std"])
        )
        # Flatten multi-index columns for UI tables.
        summary.columns = [f"{a}_{b}" for a, b in summary.columns]
        summary = summary.reset_index().sort_values("rmse_mean", na_position="last")
        return summary, pred_df

    def fit_model(self, df: pd.DataFrame, target_col: str = "utility", model_name: str = "extra_trees"):
        if model_name not in self.models:
            raise ValueError(f"Unknown model {model_name!r}; options are {list(self.models)}")
        data = df.dropna(subset=[target_col]).copy()
        X = data[self.project.parameter_names]
        y = pd.to_numeric(data[target_col], errors="coerce").to_numpy(float)
        est = clone(self.models[model_name])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            est.fit(X, y)
        return est

    def shap_or_importance(
        self,
        df: pd.DataFrame,
        target_col: str = "utility",
        model_name: str = "extra_trees",
        max_background: int = 100,
        max_eval: int = 200,
    ) -> pd.DataFrame:
        """Return feature importance using SHAP when available; otherwise permutation importance.

        For sklearn Pipeline(tree) models, native SHAP must be run on the
        transformed numeric feature matrix, not on the raw mixed-type DataFrame
        and not directly on the full Pipeline object. This method therefore:

        1. fits the selected sklearn pipeline;
        2. transforms the raw protocol table with the pipeline's feature step;
        3. runs ``shap.TreeExplainer`` on the fitted tree estimator when possible;
        4. aggregates one-hot/transformed feature SHAP values back to the original
           protocol parameter names;
        5. falls back to permutation importance if native SHAP is unsupported.
        """
        data = df.dropna(subset=[target_col]).copy()
        if len(data) < 5:
            raise ValueError("Need at least 5 rows for importance analysis.")
        X = data[self.project.parameter_names]
        y = pd.to_numeric(data[target_col], errors="coerce").to_numpy(float)
        est = self.fit_model(data, target_col=target_col, model_name=model_name)

        def _aggregate_to_parameters(feature_names, values):
            rows = []
            for pname in self.project.parameter_names:
                idx = [
                    i for i, fname in enumerate(feature_names)
                    if fname == pname
                    or str(fname).startswith(f"{pname}_")
                    or str(fname).startswith(f"{pname}=")
                    or str(fname).startswith(f"1[{pname}=")
                    or str(fname).split(":")[0] == pname
                    or str(fname).split(":")[-1] == pname
                ]
                if idx:
                    rows.append({"feature": pname, "importance": float(np.nansum(values[idx]))})
            if not rows:
                rows = [{"feature": str(f), "importance": float(v)} for f, v in zip(feature_names, values)]
            out = pd.DataFrame(rows).groupby("feature", as_index=False)["importance"].sum()
            return out.sort_values("importance", ascending=False).reset_index(drop=True)

        shap_errors: list[str] = []

        # Native tree SHAP for tree estimators inside an sklearn Pipeline.
        try:
            import shap  # type: ignore
            if isinstance(est, Pipeline) and "features" in est.named_steps and "model" in est.named_steps:
                model = est.named_steps["model"]
                feature_step = est.named_steps["features"]
                tree_like = isinstance(model, (RandomForestRegressor, ExtraTreesRegressor))
                # HistGradientBoostingRegressor support varies across SHAP versions;
                # try it, but do not promise native SHAP for it.
                tree_like = tree_like or isinstance(model, HistGradientBoostingRegressor)
                if tree_like:
                    ev = X.sample(min(max_eval, len(X)), random_state=self.random_state + 1)
                    Xe = feature_step.transform(ev)
                    if hasattr(Xe, "toarray"):
                        Xe = Xe.toarray()
                    Xe = np.asarray(Xe, dtype=float)
                    feature_names = list(feature_step.get_feature_names_out())
                    explainer = shap.TreeExplainer(model)
                    vals = explainer.shap_values(Xe)
                    vals = np.asarray(vals, dtype=float)
                    if vals.ndim == 3:
                        vals = vals[..., 0]
                    imp = np.nanmean(np.abs(vals), axis=0)
                    out = _aggregate_to_parameters(feature_names, imp)
                    out["importance_sd"] = np.nan
                    out["method"] = f"tree_shap_native_aggregated; model={model_name}"
                    return out
        except Exception as exc:
            shap_errors.append(f"native tree SHAP failed: {exc}")

        # Model-agnostic SHAP fallback. This can be slow but can work for MLP or
        # unusual estimators. If it fails, use permutation importance below.
        try:
            import shap  # type: ignore
            bg = X.sample(min(max_background, len(X)), random_state=self.random_state)
            ev = X.sample(min(max_eval, len(X)), random_state=self.random_state + 1)
            explainer = shap.Explainer(est.predict, bg)
            values = explainer(ev)
            vals = np.asarray(values.values, dtype=float)
            if vals.ndim == 3:
                vals = vals[..., 0]
            imp = np.nanmean(np.abs(vals), axis=0)
            out = pd.DataFrame({"feature": ev.columns.tolist(), "importance": imp})
            out["importance_sd"] = np.nan
            out["method"] = f"shap_model_agnostic; model={model_name}"
            return out.sort_values("importance", ascending=False).reset_index(drop=True)
        except Exception as exc:
            shap_errors.append(f"model-agnostic SHAP failed: {exc}")

        # Final robust fallback: permutation importance on the raw protocol
        # columns. This is still valid, but it is not SHAP.
        try:
            perm = permutation_importance(est, X, y, n_repeats=20, random_state=self.random_state, n_jobs=-1)
            msg = " | ".join(shap_errors) if shap_errors else "SHAP unavailable"
            return pd.DataFrame({
                "feature": X.columns,
                "importance": perm.importances_mean,
                "importance_sd": perm.importances_std,
                "method": f"permutation_importance; {msg}",
            }).sort_values("importance", ascending=False).reset_index(drop=True)
        except Exception as perm_exc:
            msg = " | ".join(shap_errors) if shap_errors else "SHAP unavailable"
            raise RuntimeError(f"Both SHAP and permutation importance failed. SHAP: {msg}; permutation: {perm_exc}")

    def symbolic_model(
        self,
        df: pd.DataFrame,
        target_col: str = "utility",
        max_terms: int = 12,
    ) -> tuple[SparseSymbolicRegressor, str, pd.DataFrame]:
        """Fit and return the sparse symbolic model, equation, and coefficient table."""
        est = SparseSymbolicRegressor(self.project, random_state=self.random_state)
        data = df.dropna(subset=[target_col]).copy()
        est.fit(data[self.project.parameter_names], data[target_col].to_numpy(float))
        return est, est.equation(max_terms=max_terms), est.coefficient_table(max_terms=max_terms)

    def symbolic_equation(self, df: pd.DataFrame, target_col: str = "utility", max_terms: int = 12) -> str:
        _, eq, _ = self.symbolic_model(df, target_col=target_col, max_terms=max_terms)
        return eq

    def export_model(
        self,
        df: pd.DataFrame,
        target_col: str = "utility",
        model_name: str = "extra_trees",
        output_path: str | Path = "doebayesopt_model.joblib",
    ) -> dict[str, str]:
        """Fit a model on all available rows and export it with project metadata."""
        import joblib
        data = df.dropna(subset=[target_col]).copy()
        if len(data) < 5:
            raise ValueError("Need at least five non-missing target values to export a fitted model.")
        est = self.fit_model(data, target_col=target_col, model_name=model_name)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(est, output_path)
        meta_path = output_path.with_suffix(output_path.suffix + ".json")
        meta = {
            "target_col": target_col,
            "model_name": model_name,
            "n_rows": int(len(data)),
            "parameter_names": self.project.parameter_names,
            "project": self.project.to_json_dict(),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        paths = {"model": str(output_path), "metadata": str(meta_path)}
        if isinstance(est, SparseSymbolicRegressor):
            eq_path = output_path.with_suffix(".equation.txt")
            coef_path = output_path.with_suffix(".coefficients.csv")
            eq_path.write_text(est.equation(), encoding="utf-8")
            est.coefficient_table().to_csv(coef_path, index=False)
            paths.update({"equation": str(eq_path), "coefficients": str(coef_path)})
        return paths

    def model_disagreement(self, observed: pd.DataFrame, candidate_pool: pd.DataFrame, target_col: str = "utility", model_names: Iterable[str] | None = None) -> pd.DataFrame:
        """Score candidates by disagreement among fitted model predictions."""
        data = observed.dropna(subset=[target_col]).copy()
        names = list(model_names or ["staged_linear_ridge", "extra_trees", "hist_gradient_boosting", "sparse_symbolic"])
        preds = []
        used = []
        for name in names:
            if name not in self.models:
                continue
            try:
                est = self.fit_model(data, target_col=target_col, model_name=name)
                preds.append(np.asarray(est.predict(candidate_pool[self.project.parameter_names]), dtype=float))
                used.append(name)
            except Exception:
                continue
        out = candidate_pool.copy()
        if preds:
            P = np.vstack(preds)
            out["model_mean_prediction"] = P.mean(axis=0)
            out["model_disagreement"] = P.std(axis=0)
            out.attrs["models_used_for_disagreement"] = used
        else:
            out["model_mean_prediction"] = np.nan
            out["model_disagreement"] = np.nan
        return out
