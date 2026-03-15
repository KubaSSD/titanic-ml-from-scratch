from typing import Any, Union

import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score
from sklearn.model_selection import BaseCrossValidator, cross_val_score

from src.pipeline import make_a_pipeline

ArrayLike = Union[pd.DataFrame, NDArray]


def accuracy_score_dataset(y_valid: ArrayLike, preds: ArrayLike) -> float:
    """Compute accuracy score between true labels and predictions."""
    return accuracy_score(y_valid, preds)


def cross_val_score_dataset(
    model: Any,
    preprocessor: Any,
    X: ArrayLike,
    y: ArrayLike,
    cv: Union[int, BaseCrossValidator],
) -> float:
    """Return mean cross-validation accuracy."""
    pipe = make_a_pipeline(model, preprocessor)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    return scores.mean()


def cross_val_folds_scores_dataset(
    model: Any,
    preprocessor: Any,
    X: ArrayLike,
    y: ArrayLike,
    cv: Union[int, BaseCrossValidator],
) -> NDArray:
    """Return cross-validation accuracy scores for each fold."""
    pipe = make_a_pipeline(model, preprocessor)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    return scores
