from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from .config import CATEGORICAL_PROTOCOL_COLUMNS, NUMERIC_PROTOCOL_COLUMNS


class DataFrameColumnAligner(BaseEstimator, TransformerMixin):
    """Ensure required columns exist and are in a fixed order."""

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None):
        if self.columns is None:
            self.columns_ = list(X.columns)
        else:
            self.columns_ = list(self.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.reindex(columns=self.columns_, fill_value=0.0)


def make_protocol_preprocessor() -> ColumnTransformer:
    """sklearn preprocessor for protocol variables."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_PROTOCOL_COLUMNS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_PROTOCOL_COLUMNS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_main_effects_pipeline() -> Pipeline:
    """Main-effects encoded protocol pipeline."""
    return Pipeline(
        steps=[
            ("align", DataFrameColumnAligner(NUMERIC_PROTOCOL_COLUMNS + CATEGORICAL_PROTOCOL_COLUMNS)),
            ("preprocess", make_protocol_preprocessor()),
        ]
    )


def make_response_surface_pipeline(degree: int = 2) -> Pipeline:
    """
    Response-surface design matrix using sklearn's PolynomialFeatures.

    This replaces custom hand-written interaction and quadratic code. It will add
    all second-order terms after numeric scaling and categorical one-hot encoding.
    """
    return Pipeline(
        steps=[
            ("align", DataFrameColumnAligner(NUMERIC_PROTOCOL_COLUMNS + CATEGORICAL_PROTOCOL_COLUMNS)),
            ("preprocess", make_protocol_preprocessor()),
            ("poly", PolynomialFeatures(degree=degree, include_bias=True)),
        ]
    )


def transformed_feature_names(pipe: Pipeline) -> list[str]:
    """Retrieve feature names from a fitted sklearn pipeline when available."""
    try:
        names = pipe[:-1].get_feature_names_out()
        if "poly" in pipe.named_steps:
            return pipe.named_steps["poly"].get_feature_names_out(names).tolist()
        return names.tolist()
    except Exception:
        return [f"x{i}" for i in range(getattr(pipe, "n_features_in_", 0))]


def protocol_signature(
    df: pd.DataFrame,
    decimals: int = 3,
    columns: list[str] | None = None,
) -> pd.Series:
    """Rounded signature to avoid re-testing exact or near-exact protocols.

    Parameters
    ----------
    df:
        Protocol table.
    decimals:
        Numeric rounding used before hashing.
    columns:
        Optional parameter columns for generic projects. If omitted, uses the
        built-in SPRI protocol columns.
    """
    cols = columns or (NUMERIC_PROTOCOL_COLUMNS + CATEGORICAL_PROTOCOL_COLUMNS)
    x = df.reindex(columns=cols).copy()
    for col in cols:
        if col in x and pd.api.types.is_numeric_dtype(x[col]):
            x[col] = x[col].astype(float).round(decimals)
    return x.astype(str).agg("|".join, axis=1)


def make_96_well_positions(n: int = 96, rng: np.random.Generator | None = None) -> list[str]:
    """Return randomized 96-well positions."""
    if rng is None:
        rng = np.random.default_rng()
    wells = [f"{row}{col}" for row in "ABCDEFGH" for col in range(1, 13)]
    if n > 96:
        raise ValueError("Cannot place more than 96 samples on one 96-well plate.")
    return rng.choice(wells, size=n, replace=False).tolist()
