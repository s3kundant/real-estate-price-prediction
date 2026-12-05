
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from data_loader import PROJECT_ROOT, load_split_data
from metrics import evaluate_cv, print_metrics


def build_baseline_model():
    return DummyRegressor(strategy="median")


def train_baseline():
    reports_path = PROJECT_ROOT / "reports" / "metrics"

    reports_path.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = load_split_data()

    model = build_baseline_model()

    cv_metrics = evaluate_cv(
        model,
        X_train,
        y_train
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_train.iloc[:5])

    assert np.isfinite(predictions).all()
    assert np.allclose(predictions, y_train.median())

    results = pd.DataFrame([
        {
            "model": "Baseline",
            "strategy": "median",
            **cv_metrics
        }
    ])

    results.to_csv(
        reports_path / "baseline_metrics.csv",
        index=False
    )

    print("Базовая модель успешно обучена.")

    print(f"\nКоличество обучающих объектов: {len(X_train)}")
    print(f"Медианная стоимость: ${y_train.median():,.2f}")

    print("\nРезультаты кросс-валидации:")
    print_metrics(cv_metrics)

    print("\nПример предсказаний:")
    print(predictions)

    print(f"\nРезультаты сохранены в: {reports_path}")
    print("Все проверки пройдены.")


if __name__ == "__main__":
    train_baseline()
