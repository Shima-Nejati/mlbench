"""
models.py — Model registry with a unified sklearn-compatible interface.
Adding a new model = one entry in MODEL_REGISTRY + one factory function.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

# Model Registry: maps model names to factory functions
def get_model(name: str, params: dict):
    """
    Return an instantiated sklearn-compatible model by name.
    Raises ValueError for unknown model names.
    """
    registry = {
        "LogisticRegression": _logistic_regression,
        "RandomForest": _random_forest,
        "XGBoost": _xgboost,
        "LightGBM": _lightgbm,
        "MLP": _mlp,
    }

    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Available: {list(registry.keys())}")
    # Return the instantiated model with parameters
    return registry[name](params)


""" Model Factory Functions """
def _logistic_regression(params: dict):
    """ Logistic regression is used as a baseline model for classification tasks. """
    return LogisticRegression(**params)


def _random_forest(params: dict):
    """Random forest is used for its robustness and strong performance on tabular data."""
    return RandomForestClassifier(**params)


def _xgboost(params: dict):
    """XGBoost is a powerful gradient boosting library often used in ML competitions."""
    try:
        return XGBClassifier(**params)
    except ImportError:
        raise ImportError("xgboost not installed. Run: pip install xgboost")


def _lightgbm(params: dict):
    """LightGBM is a fast and scalable gradient boosting library."""
    try:
        
        return LGBMClassifier(**params)
    except ImportError:
        raise ImportError("lightgbm not installed. Run: pip install lightgbm")


def _mlp(params: dict):
    """Multi-layer perceptron is used for its ability to learn non-linear relationships."""
    # hidden_layer_sizes must be a tuple for sklearn
    if "hidden_layer_sizes" in params:
        params = {**params, "hidden_layer_sizes": tuple(params["hidden_layer_sizes"])}
    return MLPClassifier(**params)
