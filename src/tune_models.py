
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from data_loader import PROJECT_ROOT, RANDOM_STATE, load_split_data
from feature_engineering import build_feature_transformer
from metrics import evaluate_cv, print_metrics
from preprocessing import build_preprocessor
from train_catboost import build_catboost_model
from train_random_forest import build_random_forest_model


def build_ridge_model():
    return Pipeline(
        steps=[
            ("feature_engineering", build_feature_transformer()),
            ("preprocessing", build_preprocessor()),
            ("model", Ridge())
        ]
    )


def get_search_configs(X_train):
    return {
        "Ridge": {
            "model": build_ridge_model(),
            "params": {
                "model__alpha": [0.1, 1.0, 10.0, 100.0]
            },
            "n_iter": 4
        },
        "Random Forest": {
            "model": build_random_forest_model(),
            "params": {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [10, 20, None],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": [0.7, 1.0]
            },
            "n_iter": 5
        },
        "CatBoost": {
            "model": build_catboost_model(X_train),
            "params": {
                "model__iterations": [400, 600, 800],
                "model__depth": [4, 6, 8],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__l2_leaf_reg": [3, 5, 7]
            },
            "n_iter": 5
        }
    }


def tune_models():
    reports_path = PROJECT_ROOT / "reports" / "tuning"
    reports_path.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = load_split_data()

    configs = get_search_configs(X_train)

    cv = KFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    summaries = []

    for name, config in configs.items():
        print(f"\nНачат подбор параметров: {name}", flush=True)

        model = config["model"]
        clone(model)

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=config["params"],
            n_iter=config["n_iter"],
            scoring="neg_mean_absolute_error",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
            verbose=1,
            error_score="raise",
            return_train_score=False
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        best_params = search.best_params_
        best_mae = -search.best_score_

        assert np.isfinite(best_mae)

        results = pd.DataFrame(search.cv_results_)
        results = results.sort_values("rank_test_score")

        results.to_csv(
            reports_path / f"{name.lower().replace(' ', '_')}_search.csv",
            index=False
        )

        params_path = (
            reports_path
            / f"{name.lower().replace(' ', '_')}_best_params.json"
        )

        with open(params_path, "w", encoding="utf-8") as file:
            json.dump(
                best_params,
                file,
                ensure_ascii=False,
                indent=4
            )

        summaries.append({
            "model": name,
            "best_cv_mae": best_mae,
            "best_params": json.dumps(
                best_params,
                ensure_ascii=False
            )
        })

        print(f"\nЛучшая MAE: ${best_mae:,.2f}")
        print(f"Лучшие параметры: {best_params}")

    summary_df = pd.DataFrame(summaries)
    summary_df = summary_df.sort_values(
        "best_cv_mae"
    ).reset_index(drop=True)

    summary_df.to_csv(
        reports_path / "tuning_summary.csv",
        index=False
    )

    print("\nРезультаты подбора гиперпараметров:")
    print(summary_df.to_string(index=False))

    print(f"\nРезультаты сохранены в: {reports_path}")
    print("Подбор гиперпараметров завершён.")


if __name__ == "__main__":
    tune_models()
