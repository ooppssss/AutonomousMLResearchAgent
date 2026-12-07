"""Declarative preprocessing pipeline builder (DATA_MODELS.md, PRD 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from research_agent.models import PreprocessSpec


class ColumnDropper(BaseEstimator, TransformerMixin):
    """Drop declared columns deterministically."""

    def __init__(self, drop_columns: list[str] | None = None) -> None:
        self.drop_columns = drop_columns or []

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ColumnDropper":
        self.kept_columns_ = [c for c in X.columns if c not in self.drop_columns]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_columns_].copy()


def _safe_log1p(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    return np.log1p(np.clip(arr, a_min=0.0, a_max=None))


def build_preprocessor(X_sample: pd.DataFrame, spec: PreprocessSpec) -> Pipeline:
    """Build a declarative sklearn preprocessing Pipeline from PreprocessSpec."""
    kept_cols = [c for c in X_sample.columns if c not in spec.drop_columns]
    X_sub = X_sample[kept_cols]
    num_cols = [c for c in kept_cols if pd.api.types.is_numeric_dtype(X_sub[c])]
    cat_cols = [c for c in kept_cols if c not in num_cols]
    log_cols = [c for c in spec.log_columns if c in num_cols]
    plain_num_cols = [c for c in num_cols if c not in log_cols]

    transformers = []
    if plain_num_cols:
        steps = []
        if spec.impute == "median_mode":
            steps.append(("imp", SimpleImputer(strategy="median")))
        if spec.scale == "standard":
            steps.append(("sc", StandardScaler()))
        if not steps:
            steps.append(("pass", "passthrough"))
            transformers.append(("num", "passthrough", plain_num_cols))
        else:
            transformers.append(("num", Pipeline(steps), plain_num_cols))

    if log_cols:
        steps = []
        if spec.impute == "median_mode":
            steps.append(("imp", SimpleImputer(strategy="median")))
        steps.append(("log1p", FunctionTransformer(_safe_log1p, feature_names_out="one-to-one")))
        if spec.scale == "standard":
            steps.append(("sc", StandardScaler()))
        transformers.append(("log_num", Pipeline(steps), log_cols))

    if cat_cols:
        steps = []
        if spec.impute == "median_mode":
            steps.append(("imp", SimpleImputer(strategy="most_frequent")))
        if spec.encode == "onehot":
            steps.append(("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
        else:
            steps.append(("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)))
        transformers.append(("cat", Pipeline(steps), cat_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([
        ("drop", ColumnDropper(spec.drop_columns)),
        ("ct", ct),
    ])
