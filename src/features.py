from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd


def prepare_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    use_fare_transform: bool = True,
    use_age_transform: bool = False,
    drop_embarked: bool = False,
    fare_transform_fn: Optional[
        Callable[[pd.DataFrame, pd.DataFrame], Tuple[pd.DataFrame, pd.DataFrame]]
    ] = None,
    fare_lower: float = 0,
    fare_upper: float = 1,
    fare_use_log: bool = False,
    fare_use_binning: bool = False,
    age_bins: List[int] = [0, 12, 18, 35, 50, 80],
    age_labels: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Prepare features for modeling, with flexible Fare and Age transformations.

    Args:
        train, test: pd.DataFrame
        use_fare_transform (bool): whether to transform Fare
        use_age_transform (bool): whether to transform Age
        fare_transform_fn (callable or None): custom Fare transform function
        fare_lower, fare_upper (float): quantiles for Fare clipping
        fare_use_log (bool): apply log1p transformation to Fare_rel
        age_bins (list): bins for Age
        age_labels (list): labels for Age bins

    Returns:
        X, y, X_test
    """
    X, X_test = drop_unnecessary_cols(train, test)
    X = X.drop(columns=["Survived"])
    y = train["Survived"]
    
    
    if drop_embarked:
        X = X.drop(
        ["Embarked"], axis=1
        ) 
        X_test = X_test.drop(["Embarked"], axis=1)

    if use_fare_transform:
        if fare_transform_fn is None:
            X, X_test = process_fare_feature(
                X,
                X_test,
                lower=fare_lower,
                upper=fare_upper,
                use_log=fare_use_log,
                use_binning=fare_use_binning,
            )
        else:
            X, X_test = fare_transform_fn(X, X_test)

    if use_age_transform:
        X, X_test = process_age_feature(X, X_test, bins=age_bins, labels=age_labels)

    return X, y, X_test


def drop_unnecessary_cols(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X = train.drop(
        ["Name", "Ticket", "Cabin"], axis=1
    )  # Cabin also because too many missing values
    X_test = test.drop(["Name", "Ticket", "Cabin"], axis=1)
    return X, X_test


def process_age_feature(
    train: pd.DataFrame,
    test: pd.DataFrame,
    bins: List[int] = [0, 12, 18, 35, 50, 80],
    labels: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Process the Age feature for logistic regression:
    - Option 1: Bin Age into meaningful groups (default: Child, Teen, YoungAdult, Adult, Senior)
    - Optionally, can add other transformations if needed in the future.

    Args:
        train (pd.DataFrame): training dataset
        test (pd.DataFrame): test dataset
        bins (list): edges of age bins
        labels (list): labels for the bins

    Returns:
        train, test: modified datasets with 'Age_bin' and without original 'Age'
    """
    train = train.copy()
    test = test.copy()

    if labels is None:
        labels = ["Child", "Teen", "YoungAdult", "Adult", "Senior"]

    train["Age_bin"] = pd.cut(train["Age"], bins=bins, labels=labels)
    test["Age_bin"] = pd.cut(test["Age"], bins=bins, labels=labels)

    train = train.drop(columns=["Age"])
    test = test.drop(columns=["Age"])

    return train, test


def process_fare_feature(
    train: pd.DataFrame,
    test: pd.DataFrame,
    lower: float = 0,
    upper: float = 0,
    use_log: bool = False,
    use_binning: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Tworzy cechę Fare_rel i dzieli ją na binned, opcjonalnie z clippingiem.
    """
    train = train.copy()
    test = test.copy()

    # Normalization relative to the median of Pclass
    fare_stats = train.groupby("Pclass")["Fare"].median()
    train["Fare_rel"] = train["Fare"] / train["Pclass"].map(fare_stats)
    test["Fare_rel"] = test["Fare"] / train["Pclass"].map(fare_stats)

    # Clipping
    lower_val = train["Fare_rel"].quantile(lower)
    upper_val = train["Fare_rel"].quantile(upper)
    train["Fare_rel"] = train["Fare_rel"].clip(lower_val, upper_val)
    test["Fare_rel"] = test["Fare_rel"].clip(lower_val, upper_val)

    # Logarithm optional
    if use_log:
        train["Fare_rel"] = np.log1p(train["Fare_rel"])
        test["Fare_rel"] = np.log1p(test["Fare_rel"])

    # Binning
    if use_binning:
        bins = [0, 0.5, 0.75, 1.0, 1.5, 3.5, 10.0]
        labels = ["VeryLow", "Low", "MediumLow", "Medium", "MediumHigh", "High"]
        if labels is None:
            labels = [f"F{i+1}" for i in range(bins)]

        train["Fare_bin"] = pd.cut(train["Fare_rel"], bins=bins, labels=labels)
        test["Fare_bin"] = pd.cut(test["Fare_rel"], bins=bins, labels=labels)

        train = train.drop(columns=["Fare_rel"])
        test = test.drop(columns=["Fare_rel"])

    train = train.drop(columns=["Fare"])
    test = test.drop(columns=["Fare"])

    return train, test


def preprocess_data(
    preprocessor,
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    X_test: pd.DataFrame,
    categorical_cols: List[str],
    numerical_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X_train_proc = preprocessor.fit_transform(X_train)
    X_valid_proc = preprocessor.transform(X_valid)
    X_test_proc = preprocessor.transform(X_test)

    cat_features = preprocessor.named_transformers_["cat"][
        "onehot"
    ].get_feature_names_out(categorical_cols)

    all_cols = numerical_cols + list(cat_features)

    return (
        pd.DataFrame(X_train_proc, columns=all_cols, index=X_train.index),
        pd.DataFrame(X_valid_proc, columns=all_cols, index=X_valid.index),
        pd.DataFrame(X_test_proc, columns=all_cols, index=X_test.index),
    )


def add_target_column(
    X_train_df: pd.DataFrame,
    X_valid_df: pd.DataFrame,
    y_train: pd.Series,
    y_valid: pd.Series,
    target_name: str = "Survived",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X_train_df.insert(0, target_name, y_train.values)
    X_valid_df.insert(0, target_name, y_valid.values)

    return X_train_df, X_valid_df


def add_passenger_id(
    X_train_df: pd.DataFrame,
    X_valid_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X_train_df.insert(0, "PassengerId", X_train["PassengerId"])
    X_valid_df.insert(0, "PassengerId", X_valid["PassengerId"])
    X_test_df.insert(0, "PassengerId", X_test["PassengerId"])

    return X_train_df, X_valid_df, X_test_df
