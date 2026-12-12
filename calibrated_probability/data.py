"""Dataset loading and leakage-safe data splitting."""

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DataSplits:
    X_train: pd.DataFrame
    X_calibration: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_calibration: pd.Series
    y_test: pd.Series


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load Wisconsin Diagnostic breast cancer features and malignant labels."""
    dataset = load_breast_cancer(as_frame=True)
    features = dataset.data.copy()

    # In scikit-learn's dataset, malignant is class 0 and benign is class 1.
    # Make the clinically relevant malignant outcome the positive class.
    malignant = (dataset.target == 0).astype("int8").rename("malignant")
    return features, malignant


def split_dataset(
    features: pd.DataFrame,
    target: pd.Series,
    random_state: int = 42,
) -> DataSplits:
    """Create stratified 60/20/20 train, calibration, and test partitions."""
    X_train, X_remaining, y_train, y_remaining = train_test_split(
        features,
        target,
        test_size=0.4,
        random_state=random_state,
        stratify=target,
    )
    X_calibration, X_test, y_calibration, y_test = train_test_split(
        X_remaining,
        y_remaining,
        test_size=0.5,
        random_state=random_state,
        stratify=y_remaining,
    )
    return DataSplits(
        X_train=X_train,
        X_calibration=X_calibration,
        X_test=X_test,
        y_train=y_train,
        y_calibration=y_calibration,
        y_test=y_test,
    )
