from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.features import add_target_column, prepare_features, preprocess_data
from src.io import load_train_test_data, prepare_interim, save_data
from src.pipeline import build_preprocessor, get_columns


def main(
    input_train_path: Path = RAW_DATA_DIR / "train.csv",
    input_test_path: Path = RAW_DATA_DIR / "test.csv",
    output_interim_train_path: Path = INTERIM_DATA_DIR / "interim_train.csv",
    output_interim_valid_path: Path = INTERIM_DATA_DIR / "interim_valid.csv",
    output_interim_test_path: Path = INTERIM_DATA_DIR / "interim_test.csv",
    output_processed_train_path: Path = PROCESSED_DATA_DIR / "processed_train.csv",
    output_processed_valid_path: Path = PROCESSED_DATA_DIR / "processed_valid.csv",
    output_processed_test_path: Path = PROCESSED_DATA_DIR / "processed_test.csv",
) -> None:
    # Wczytanie surowych danych
    train: pd.DataFrame
    test: pd.DataFrame
    train, test = load_train_test_data(input_train_path, input_test_path)

    # Przygotowanie cech
    X: pd.DataFrame
    y: pd.Series
    X_test: pd.DataFrame
    X, y, X_test = prepare_features(train, test)

    # Podział na zbiór treningowy i walidacyjny
    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, train_size=0.8, test_size=0.2, random_state=0
    )

    # Pobranie listy kolumn
    numerical_cols: list[str]
    categorical_cols: list[str]
    numerical_cols, categorical_cols = get_columns(X)

    # Budowa preprocesora
    preprocessor = build_preprocessor(numerical_cols, categorical_cols)

    # Preprocessing danych
    X_train_df: pd.DataFrame
    X_valid_df: pd.DataFrame
    X_test_df: pd.DataFrame
    X_train_df, X_valid_df, X_test_df = preprocess_data(
        preprocessor, X_train, X_valid, X_test, categorical_cols, numerical_cols
    )

    # Dodanie kolumny celu
    X_train_df, X_valid_df = add_target_column(X_train_df, X_valid_df, y_train, y_valid)

    # Przygotowanie danych do etapów interim (dodanie PassengerId)
    X_train_interim: pd.DataFrame
    X_valid_interim: pd.DataFrame
    X_test_interim: pd.DataFrame
    X_train_interim, X_valid_interim, X_test_interim = prepare_interim(
        X_train,
        X_valid,
        X_test,
        X_train_df.copy(),
        X_valid_df.copy(),
        X_test_df.copy(),
    )

    # Zapis danych interim
    save_data(
        X_train_interim,
        X_valid_interim,
        X_test_interim,
        output_interim_train_path,
        output_interim_valid_path,
        output_interim_test_path,
    )

    # Zapis danych przetworzonych
    save_data(
        X_train_df,
        X_valid_df,
        X_test_df,
        output_processed_train_path,
        output_processed_valid_path,
        output_processed_test_path,
    )


if __name__ == "__main__":
    main()
