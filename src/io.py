from pathlib import Path
from typing import Tuple
import pandas as pd

from src.features import add_passenger_id


def load_train_test_data(
    train_path: Path, test_path: Path
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    return load_many(train_path, test_path)


def load_data(data_path: Path) -> pd.DataFrame:
    return pd.read_csv(data_path)


def load_many(*paths: Path) -> Tuple[pd.DataFrame, ...]:
    return tuple(pd.read_csv(path) for path in paths)


def save_data(
    X_train_df: pd.DataFrame,
    X_valid_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
    train_path: Path,
    valid_path: Path,
    test_path: Path,
) -> None:
    X_train_df.to_csv(train_path, index=False)
    X_valid_df.to_csv(valid_path, index=False)
    X_test_df.to_csv(test_path, index=False)


def prepare_interim(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    X_test: pd.DataFrame,
    X_train_df: pd.DataFrame,
    X_valid_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return add_passenger_id(X_train_df, X_valid_df, X_test_df, X_train, X_valid, X_test)


def read_processed_data(
    proc_train_path: Path, proc_valid_path: Path
) -> Tuple[pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    proc_train = load_data(proc_train_path)
    proc_valid = load_data(proc_valid_path)

    proc_y_train: pd.Series = proc_train["Survived"]
    proc_y_valid: pd.Series = proc_valid["Survived"]
    proc_X_train: pd.DataFrame = proc_train.drop(columns=["Survived"])
    proc_X_valid: pd.DataFrame = proc_valid.drop(columns=["Survived"])

    return proc_y_train, proc_y_valid, proc_X_train, proc_X_valid
