"""
datasets.py — Load and preprocess benchmark datasets.
Each loader returns (X_train, X_test, y_train, y_test) as numpy arrays.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_dataset(name: str, test_size: float = 0.2, random_state: int = 42):
    """
    Route to the correct loader by dataset name.
    Returns: X_train, X_test, y_train, y_test
    """
    loaders = {
        "iris": _load_iris,
        "titanic": _load_titanic,
        "adult_income": _load_adult_income,
    }

    if name not in loaders:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(loaders.keys())}")

    X, y = loaders[name]()
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

# Load datasets methods
def _load_iris():
    """The Iris dataset is a classic multi-class classification problem with 150 samples and 4 features."""
    data = load_iris()
    X = StandardScaler().fit_transform(data.data)
    y = data.target
    return X, y


def _load_titanic():
    """The Titanic dataset is a classic binary classification problem with 891 samples and 10 features."""
    import seaborn as sns
    df = sns.load_dataset("titanic")

    # Keep useful features, drop leaky/redundant columns
    features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    df = df[features + ["survived"]].dropna()

    # Encode categoricals
    df["sex"] = LabelEncoder().fit_transform(df["sex"])
    df["embarked"] = LabelEncoder().fit_transform(df["embarked"])

    X = StandardScaler().fit_transform(df[features].values)
    y = df["survived"].values
    return X, y


def _load_adult_income():
    """
    Loads the Adult Income dataset from OpenML.
    Falls back to a small synthetic substitute if network is unavailable.
    """
    try:
        from sklearn.datasets import fetch_openml
        data = fetch_openml(data_id=1590, as_frame=True, parser="auto")
        df = data.frame.dropna()

        # Target: >50K or <=50K
        y = (df["class"].str.strip() == ">50K").astype(int).values

        # Drop target column
        df = df.drop(columns=["class"])

        # Encode all categoricals
        for col in df.select_dtypes(include="category").columns:
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

        X = StandardScaler().fit_transform(df.values.astype(float))
        return X, y

    except Exception as e:
        print(f"  [warning] Could not load adult_income from OpenML ({e}). Using synthetic fallback.")
        return _synthetic_fallback()


def _synthetic_fallback(n_samples: int = 1000, n_features: int = 14):
    """Simple synthetic binary classification dataset as a fallback."""
    from sklearn.datasets import make_classification
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=8,
        random_state=42,
    )
    return StandardScaler().fit_transform(X), y
