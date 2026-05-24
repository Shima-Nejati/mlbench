"""
runner.py — Core benchmark loop.
For every (dataset × model) pair: load, train, evaluate, record results.
"""

import time
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize

from benchmarks.datasets import load_dataset
from benchmarks.models import get_model

warnings.filterwarnings("ignore")


def run_benchmarks(config: dict) -> pd.DataFrame:
    """
    Main loop. Returns a DataFrame with one row per (dataset, model) pair.
    """
    eval_cfg = config.get("evaluation", {})
    test_size = eval_cfg.get("test_size", 0.2)
    random_state = eval_cfg.get("random_state", 42)
    requested_metrics = config.get("metrics", ["accuracy", "f1", "roc_auc"])

    results = []

    datasets = [d for d in config["datasets"]]
    models = [m for m in config["models"] if m.get("enabled", True)]

    for ds_cfg in datasets:
        ds_name = ds_cfg["name"]
        print(f"\n Dataset: {ds_name}")
        print("─" * 20)

        try:
            X_train, X_test, y_train, y_test = load_dataset(
                ds_name, test_size=test_size, random_state=random_state
            )
        except Exception as e:
            print(f"  [error] Could not load dataset: {e}")
            continue

        for model_cfg in models:
            model_name = model_cfg["name"]
            params = model_cfg.get("params", {})

            print(f" Running {model_name:<22}", end=" ", flush=True)

            try:
                model = get_model(model_name, params)

                # We train the model first
                t0 = time.perf_counter()
                model.fit(X_train, y_train)
                train_time = round(time.perf_counter() - t0, 3)

                # Predict
                y_pred = model.predict(X_test)
                y_proba = _get_proba(model, X_test)

                # Get metrics and store the result.
                row = {
                    "dataset": ds_name,
                    "model": model_name,
                    "train_time_s": train_time,
                }

                classes = np.unique(y_train)
                is_multiclass = len(classes) > 2

                if "accuracy" in requested_metrics:
                    row["accuracy"] = round(accuracy_score(y_test, y_pred), 4)

                if "f1" in requested_metrics:
                    avg = "macro" if is_multiclass else "binary"
                    row["f1"] = round(f1_score(y_test, y_pred, average=avg), 4)

                if "roc_auc" in requested_metrics and y_proba is not None:
                    row["roc_auc"] = round(
                        _compute_roc_auc(y_test, y_proba, classes, is_multiclass), 4
                    )
                elif "roc_auc" in requested_metrics:
                    row["roc_auc"] = None

                results.append(row)
                print(f"acc={row.get('accuracy', '?'):.4f}  time={train_time}s")

            except Exception as e:
                print(f"error: {e}")
                results.append({
                    "dataset": ds_name,
                    "model": model_name,
                    "error": str(e),
                })

    return pd.DataFrame(results)

""" Runner Helper methods """
def _get_proba(model, X_test):
    """Return probability estimates if the model supports predict_proba."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)
    return None


def _compute_roc_auc(y_test, y_proba, classes, is_multiclass: bool) -> float:
    if is_multiclass:
        y_bin = label_binarize(y_test, classes=classes)
        return roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro")
    else:
        return roc_auc_score(y_test, y_proba[:, 1])
