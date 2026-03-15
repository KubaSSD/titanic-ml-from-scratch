from typing import Optional, Any
import pandas as pd
import numpy as np


def fit_model(
    model: Any,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    X_valid: Optional[pd.DataFrame | np.ndarray] = None,
    y_valid: Optional[pd.Series | np.ndarray] = None,
    eval_every: int = 50,
) -> Any:
    """
    Fit a model with optional validation data.

    Parameters
    ----------
    model : object
        Model to train. Must have a .fit() method that optionally accepts X_valid, y_valid.
    X_train, y_train : array-like
        Training data.
    X_valid, y_valid : array-like, optional
        Validation data for tracking loss or metrics during training.
    eval_every : int
        Frequency of evaluation on validation data.

    Returns
    -------
    model
        Fitted model.
    """
    if X_valid is not None and y_valid is not None:
        model.fit(X_train, y_train, X_valid, y_valid, eval_every)
    else:
        model.fit(X_train, y_train)
    return model
