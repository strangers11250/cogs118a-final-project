"""Leak-free tabular preprocessing pipelines for mixed numeric and categorical features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def _replace_question_marks(X: pd.DataFrame) -> pd.DataFrame:
    """Defensively normalize any literal '?' tokens to np.nan inside the pipeline."""
    if not isinstance(X, pd.DataFrame):
        arr = np.asarray(X, dtype=object)
        mask = np.vectorize(lambda v: isinstance(v, str) and v.strip() == "?")(arr)
        if mask.any():
            arr = arr.copy()
            arr[mask] = np.nan
        return arr
    out = X.copy()
    for col in out.columns:
        s = out[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype("object")
        mask = s.notna() & (s.astype(str).str.strip() == "?")
        if mask.any():
            s = s.copy()
            s.loc[mask] = np.nan
            out[col] = s
    return out


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a ColumnTransformer that imputes, encodes, and scales strictly within CV folds."""
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("normalize_missing", FunctionTransformer(_replace_question_marks, validate=False)),
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")
