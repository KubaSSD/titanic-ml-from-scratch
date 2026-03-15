import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline
from typing import Union

ArrayLike = Union[pd.DataFrame, NDArray[np.float64]]


def predict_dataset(pipe: Pipeline, X: ArrayLike) -> NDArray:
    """Predict labels for X using a trained pipeline."""
    return pipe.predict(X)


def predict_proba_dataset(pipe: Pipeline, X: ArrayLike) -> NDArray:
    """Predict class probabilities for X using a trained pipeline."""
    return pipe.predict_proba(X)
