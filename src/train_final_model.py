
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_loader import (
    PROJECT_ROOT,
    RANDOM_STATE,
    load_split_data
)
from compare_models import build_comparison_models
from explain_model import load_best_model_name
from metrics import calculate_metrics, print_metrics


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


def create_final_plots(predictions_df, reports_path):
    actual = predictions_df["actual_price"]
    predicted = predictions_df["predicted_price"]
    residuals = predictions_df["residual"]

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    fig, ax = plt.subplots(figsize=(9, 8))

    ax.scatter(
        actual,
        predicted,
        alpha=0.65
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        color="red",
        label="Идеальный прогноз"
    )

    ax.set_xlabel("Фактическая стоимость, USD")
    ax.set_ylabel("Предсказанная стоимость, USD")
    ax.set_title("Фактическая и предсказанная стоимость")
    ax.legend()
    ax.grid(alpha=0.3)

    save_plot(
        fig,
        reports_path / "actual_vs_predicted.png"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        predicted,
        residuals,
        alpha=0.65
    )

    ax.axhline(
        y=0,
        color="red",
        linestyle="--"
    )

    ax.set_xlabel("Предсказанная стоимость, USD")
    ax.set_ylabel("Остаток, USD")
    ax.set_title("Анализ остатков модели")
    ax.grid(alpha=0.3)

    save_plot(
        fig,
        reports_path / "residuals.png"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        residuals,
        bins=30,
        edgecolor="black",
        alpha=0.75
    )

    ax.axvline(
        x=0,
        color="red",
        linestyle="--"
    )

    ax.set_xlabel("Ошибка прогнозирования, USD")
    ax.set_ylabel("Количество объектов")
    ax.set_title("Распределение ошибок модели")
    ax.grid(alpha=0.3)

    save_plot(
        fig,
        reports_path / "error_distribution.png"
    )


def train_final_model():
    models_path = PROJECT_ROOT / "models"
    reports_path = PROJECT_ROOT / "reports" / "final"

    models_path.mkdir(
        parents=True,
        exist_ok=True
    )

    reports_path.mkdir(
        parents=True,
        exist_ok=True
    )

    X_train, X_test, y_train, y_test = load_split_data()

    best_model_name = load_best_model_name()

    models = build_comparison_models(X_train)

    if best_model_name not in models:
        raise ValueError(
            f"Модель не найдена: {best_model_name}"
        )

    model = models[best_model_name]

    print(f"Выбранная модель: {best_model_name}")
    print(f"Обучающих объектов: {len(X_train)}")
    print(f"Тестовых объектов: {len(X_test)}")

    print(
        "\nИтоговое обучение модели...",
        flush=True
    )

    model.fit(X_train, y_train)

    print(
        "Оценка на тестовой выборке...",
        flush=True
    )

    predictions = model.predict(X_test)

    assert len(predictions) == len(y_test)
    assert np.isfinite(predictions).all()

    test_metrics = calculate_metrics(
        y_test,
        predictions
    )

    assert np.isfinite(
        list(test_metrics.values())
    ).all()

    baseline = models["Baseline"]

    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    improvement = (
        (
            baseline_metrics["MAE"]
            - test_metrics["MAE"]
        )
        / baseline_metrics["MAE"]
        * 100
        if baseline_metrics["MAE"] > 0
        else None
    )

    results = pd.DataFrame([
        {
            "model": "Baseline",
            **baseline_metrics
        },
        {
            "model": best_model_name,
            **test_metrics
        }
    ])

    results.to_csv(
        reports_path / "test_metrics.csv",
        index=False
    )

    predictions_df = pd.DataFrame({
        "row_index": X_test.index,
        "actual_price": y_test.to_numpy(),
        "predicted_price": predictions
    })

    predictions_df["residual"] = (
        predictions_df["actual_price"]
        - predictions_df["predicted_price"]
    )

    predictions_df["absolute_error"] = (
        predictions_df["residual"].abs()
    )

    predictions_df.to_csv(
        reports_path / "test_predictions.csv",
        index=False
    )

    create_final_plots(
        predictions_df,
        reports_path
    )

    model_path = models_path / "best_model.joblib"

    joblib.dump(
        model,
        model_path,
        compress=3
    )

    metadata = {
        "model": best_model_name,
        "target": "SalePrice",
        "currency": "USD",
        "random_state": RANDOM_STATE,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "feature_count": len(X_train.columns),
        "feature_names": X_train.columns.tolist(),
        "feature_dtypes": {
            column: str(dtype)
            for column, dtype in X_train.dtypes.items()
        },
        "test_metrics": test_metrics,
        "baseline_metrics": baseline_metrics,
        "mae_improvement_percent": improvement,
        "python_version": platform.python_version(),
        "library_versions": {
            name: version(name)
            for name in [
                "numpy",
                "pandas",
                "scikit-learn",
                "catboost",
                "joblib"
            ]
        },
        "created_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    with open(
        models_path / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    with open(
        reports_path / "final_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    loaded_model = joblib.load(model_path)

    restored_predictions = loaded_model.predict(
        X_test
    )

    np.testing.assert_allclose(
        predictions,
        restored_predictions,
        rtol=1e-8,
        atol=1e-5
    )

    X_train.iloc[:5].to_csv(
        reports_path / "example_input.csv",
        index=False
    )

    print("\nИтоговые метрики модели:")
    print_metrics(test_metrics)

    print("\nМетрики базовой модели:")
    print_metrics(baseline_metrics)

    if improvement is not None:
        print(
            f"\nСнижение MAE относительно Baseline: "
            f"{improvement:.2f}%"
        )

    print("\nПримеры прогнозов:")

    print(
        predictions_df.head(10)
        .round(2)
        .to_string(index=False)
    )

    print(f"\nМодель сохранена: {model_path}")

    print(
        "Проверка сохранения и загрузки модели пройдена."
    )

    print("Итоговое обучение успешно завершено.")


if __name__ == "__main__":
    train_final_model()
