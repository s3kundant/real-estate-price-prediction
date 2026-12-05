
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import KFold, cross_validate

from data_loader import RANDOM_STATE


CV_SPLITS = 5


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred))
    }


def build_cv():
    return KFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )


def evaluate_cv(model, X, y):
    scoring = {
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    }

    scores = cross_validate(
        model,
        X,
        y,
        cv=build_cv(),
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    mae = -scores["test_MAE"]
    rmse = -scores["test_RMSE"]
    r2 = scores["test_R2"]

    return {
        "MAE_mean": float(mae.mean()),
        "MAE_std": float(mae.std()),
        "RMSE_mean": float(rmse.mean()),
        "RMSE_std": float(rmse.std()),
        "R2_mean": float(r2.mean()),
        "R2_std": float(r2.std())
    }


def print_metrics(metrics):
    for name, value in metrics.items():
        print(f"{name}: {value:,.4f}")
