
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from data_loader import PROJECT_ROOT, load_split_data
from feature_engineering import build_feature_transformer
from preprocessing import build_preprocessor
from metrics import evaluate_cv, print_metrics


def build_linear_regression_model():
    return Pipeline(
        steps=[
            ("feature_engineering", build_feature_transformer()),
            ("preprocessing", build_preprocessor()),
            ("model", LinearRegression())
        ]
    )


def train_linear_regression():
    reports_path = PROJECT_ROOT / "reports" / "metrics"

    reports_path.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = load_split_data()

    model = build_linear_regression_model()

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
            "model": "Linear Regression",
            **cv_metrics
        }
    ])

    results.to_csv(
        reports_path / "linear_regression_metrics.csv",
        index=False
    )

    print("Линейная регрессия успешно обучена.")

    print(f"\nКоличество обучающих объектов: {len(X_train)}")

    print("\nРезультаты кросс-валидации:")
    print_metrics(cv_metrics)

    baseline_path = reports_path / "baseline_metrics.csv"

    if baseline_path.exists():
        baseline_metrics = pd.read_csv(baseline_path)

        baseline_mae = float(
            baseline_metrics.loc[0, "MAE_mean"]
        )

        model_mae = cv_metrics["MAE_mean"]

        improvement = (
            (baseline_mae - model_mae)
            / baseline_mae
            * 100
        )

        print("\nСравнение с базовой моделью:")
        print(f"Baseline MAE: ${baseline_mae:,.2f}")
        print(f"Linear Regression MAE: ${model_mae:,.2f}")
        print(f"Снижение MAE: {improvement:.2f}%")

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
    train_linear_regression()
