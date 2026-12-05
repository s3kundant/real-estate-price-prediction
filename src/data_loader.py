
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ames_housing.csv"

TARGET_COLUMN = "SalePrice"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Датасет не найден: {DATA_PATH}. "
            "Запустите python src/download_data.py"
        )

    df = pd.read_csv(DATA_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError("Целевая переменная отсутствует.")

    if df.empty:
        raise ValueError("Датасет пуст.")

    if not pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
        raise ValueError("Целевая переменная должна быть числовой.")

    if not np.isfinite(df[TARGET_COLUMN]).all():
        raise ValueError("Целевая переменная содержит некорректные значения.")

    return df


def split_data(df):
    X = df.drop(
        columns=[TARGET_COLUMN, "Id"],
        errors="ignore"
    )

    y = df[TARGET_COLUMN].copy()

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )


def load_split_data():
    df = load_data()

    return split_data(df)


def validate_split(X_train, X_test, y_train, y_test):
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)

    assert X_train.index.intersection(X_test.index).empty
    assert X_train.columns.equals(X_test.columns)

    assert TARGET_COLUMN not in X_train.columns
    assert TARGET_COLUMN not in X_test.columns

    assert "Id" not in X_train.columns
    assert "Id" not in X_test.columns

    assert np.isfinite(y_train).all()
    assert np.isfinite(y_test).all()


def main():
    X_train, X_test, y_train, y_test = load_split_data()

    validate_split(
        X_train,
        X_test,
        y_train,
        y_test
    )

    total_samples = len(X_train) + len(X_test)

    print("Разделение данных успешно завершено.")

    print(f"\nВсего объектов: {total_samples}")
    print(f"Количество входных признаков: {X_train.shape[1]}")

    print("\nРазмеры выборок:")
    print(f"X_train: {X_train.shape}")
    print(f"X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test: {y_test.shape}")

    print("\nСоотношение выборок:")
    print(f"Обучающая: {len(X_train) / total_samples:.1%}")
    print(f"Тестовая: {len(X_test) / total_samples:.1%}")

    print(f"\nRandom state: {RANDOM_STATE}")
    print("Пересечение выборок отсутствует.")
    print("Все проверки пройдены.")


if __name__ == "__main__":
    main()
