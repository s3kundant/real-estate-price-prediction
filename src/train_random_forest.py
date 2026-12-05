
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from data_loader import PROJECT_ROOT, RANDOM_STATE, load_split_data
from feature_engineering import build_feature_transformer
from preprocessing import build_preprocessor
from metrics import evaluate_cv, print_metrics


def build_random_forest_model():
    return Pipeline(
        steps=[
            ("feature_engineering", build_feature_transformer()),
            ("preprocessing", build_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_split=2,
                    min_samples_leaf=1,
                    max_features=1.0,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]
    )


def train_random_forest():
    reports_path = PROJECT_ROOT / "reports" / "metrics"

    reports_path.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = load_split_data()

    model = build_random_forest_model()

    cv_metrics = evaluate_cv(
        model,
        X_train,
        y_train
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_train.iloc[:5])

    assert len(predictions) == 5
    assert np.isfinite(predictions).all()
    assert np.isfinite(list(cv_metrics.values())).all()

    results = pd.DataFrame([
        {
            "model": "Random Forest",
            **cv_metrics
        }
    ])

    results.to_csv(
        reports_path / "random_forest_metrics.csv",
        index=False
    )

    print("Случайный лес успешно обучен.")

    print(f"\nКоличество обучающих объектов: {len(X_train)}")

    print("\nРезультаты кросс-валидации:")
    print_metrics(cv_metrics)

    metrics_files = [
        "baseline_metrics.csv",
        "linear_regression_metrics.csv",
        "random_forest_metrics.csv"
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

            print(f"\nСнижение MAE относительно Baseline: {improvement:.2f}%")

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
    train_random_forest()
