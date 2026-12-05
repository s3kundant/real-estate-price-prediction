
from train_baseline import build_baseline_model
from train_linear_regression import build_linear_regression_model
from train_random_forest import build_random_forest_model
from train_catboost import build_catboost_model


def build_models(X):
    return {
        "Baseline": build_baseline_model(),
        "Linear Regression": build_linear_regression_model(),
        "Random Forest": build_random_forest_model(),
        "CatBoost": build_catboost_model(X)
    }
