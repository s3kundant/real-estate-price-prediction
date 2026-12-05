
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from data_loader import PROJECT_ROOT, RANDOM_STATE, load_split_data
from feature_engineering import build_feature_transformer
from catboost_preprocessing import (
    get_categorical_columns,
    build_catboost_preprocessor
)
from metrics import evaluate_cv, print_metrics


class CompatibleCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params())


def build_catboost_model(X):
    categorical_columns = get_categorical_columns(X)

    return Pipeline(
        steps=[
            ("feature_engineering", build_feature_transformer()),
            (
                "preprocessing",
                build_catboost_preprocessor(categorical_columns)
            ),
            (
                "model",
                CompatibleCatBoostRegressor(
                    iterations=1000,
                    depth=6,
                    learning_rate=0.05,
                    loss_function="RMSE",
                    cat_features=categorical_columns,
                    random_seed=RANDOM_STATE,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=-1
                )
            )
        ]
    )


def train_catboost():
    reports_path = PROJECT_ROOT / "reports" / "metrics"

    reports_path.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = load_split_data()

    categorical_columns = get_categorical_columns(X_train)

    print("Начато обучение CatBoost.")
    print(f"Количество обучающих объектов: {len(X_train)}")
    print(f"Количество категориальных признаков: {len(categorical_columns)}")

    model = build_catboost_model(X_train)

    clone(model)

    print("Проверка клонирования модели пройдена.")
    print("Выполняется кросс-валидация...", flush=True)

    cv_metrics = evaluate_cv(
        model,
        X_train,
        y_train
    )

    print("Кросс-валидация завершена.")
    print("Обучение на полной обучающей выборке...", flush=True)

    model.fit(X_train, y_train)

    predictions = model.predict(X_train.iloc[:5])

    assert len(predictions) == 5
    assert np.isfinite(predictions).all()
    assert np.isfinite(list(cv_metrics.values())).all()

    results = pd.DataFrame([
        {
            "model": "CatBoost",
            **cv_metrics
        }
    ])

    results.to_csv(
        reports_path / "catboost_metrics.csv",
        index=False
    )

    print("\nCatBoost успешно обучен.")

    print("\nРезультаты кросс-валидации:")
    print_metrics(cv_metrics)

    metrics_files = [
        "baseline_metrics.csv",
        "linear_regression_metrics.csv",
        "random_forest_metrics.csv",
        "catboost_metrics.csv"
    ]

    comparison = []

    for filename in metrics_files:
        file_path = reports_path / filename

        if file_path.exists():
            comparison.append(pd.read_csv(file_path))

    comparison_df = pd.concat(
        comparison,
        ignore_index=True
    )

    comparison_df = comparison_df[
        ["model", "MAE_mean", "RMSE_mean", "R2_mean"]
    ].sort_values(by="MAE_mean")

    print("\nСравнение моделей:")
    print(
        comparison_df.round(4).to_string(index=False)
    )

    baseline = comparison_df[
        comparison_df["model"] == "Baseline"
    ]

    if not baseline.empty:
        baseline_mae = float(
            baseline["MAE_mean"].iloc[0]
        )

        if baseline_mae > 0:
            improvement = (
                (baseline_mae - cv_metrics["MAE_mean"])
                / baseline_mae
                * 100
            )

            print(
                f"\nСнижение MAE относительно Baseline: "
                f"{improvement:.2f}%"
            )

    prediction_examples = pd.DataFrame({
        "actual_price": y_train.iloc[:5].to_numpy(),
        "predicted_price": predictions
    })

    prediction_examples["absolute_error"] = (
        prediction_examples["actual_price"]
        - prediction_examples["predicted_price"]
    ).abs()

    print("\nПримеры предсказаний на обучающих данных:")
    print(
        prediction_examples.round(2).to_string(index=False)
    )

    print(f"\nРезультаты сохранены в: {reports_path}")
    print("Все проверки пройдены.")


if __name__ == "__main__":
    train_catboost()
