from typing import List, Tuple

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_columns(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numerical_cols: List[str] = [
        c
        for c in X.columns
        if X[c].dtype in ["int64", "float64"] and c != "PassengerId"
    ]
    categorical_cols: List[str] = [
        c
        for c in X.columns
        if X[c].nunique() < 10 and X[c].dtype in ["object", "category"]
    ]
    return numerical_cols, categorical_cols


def build_preprocessor(
    numerical_cols: List[str], categorical_cols: List[str]
) -> ColumnTransformer:
    numerical_transformer: Pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer: Pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor: ColumnTransformer = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return preprocessor


def make_a_pipeline(model: BaseEstimator, preprocessor: ColumnTransformer) -> Pipeline:
    """Return a sklearn Pipeline combining preprocessor and model."""
    return Pipeline([("preprocessor", preprocessor), ("model", model)])
