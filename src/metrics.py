
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import KFold, cross_validate

from data_loader import RANDOM_STATE


CV_SPLITS = 5

SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2"
}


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


def evaluate_cv_folds(model, X, y):
    scores = cross_validate(
        model,
        X,
        y,
        cv=build_cv(),
        scoring=SCORING,
        n_jobs=1,
        error_score="raise",
        return_train_score=False
    )

    return pd.DataFrame({
        "fold": np.arange(1, CV_SPLITS + 1),
        "MAE": -scores["test_MAE"],
        "RMSE": -scores["test_RMSE"],
        "R2": scores["test_R2"],
        "fit_time": scores["fit_time"],
        "score_time": scores["score_time"]
    })


def summarize_cv(fold_results):
    summary = {}

    for metric in ["MAE", "RMSE", "R2"]:
        values = fold_results[metric].to_numpy()

        summary[f"{metric}_mean"] = float(values.mean())
        summary[f"{metric}_std"] = float(values.std())

    return summary


def evaluate_cv(model, X, y):
    fold_results = evaluate_cv_folds(model, X, y)

    return summarize_cv(fold_results)


def print_metrics(metrics):
    for name, value in metrics.items():
        print(f"{name}: {value:,.4f}")
