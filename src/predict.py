
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data_loader import PROJECT_ROOT


MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "best_model.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "models"
    / "model_metadata.json"
)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Обученная модель не найдена. "
            "Запустите python src/train_final_model.py"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Метаданные модели не найдены."
        )

    model = joblib.load(MODEL_PATH)

    with open(
        METADATA_PATH,
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    return model, metadata


def prepare_input(data, metadata):
    expected_columns = metadata["feature_names"]

    missing_columns = [
        column
        for column in expected_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Отсутствуют обязательные признаки: "
            + ", ".join(missing_columns)
        )

    prepared = data[
        expected_columns
    ].copy()

    for column, dtype in metadata["feature_dtypes"].items():
        if dtype.startswith(
            ("int", "uint", "float", "Int", "UInt", "Float")
        ):
            prepared[column] = pd.to_numeric(
                prepared[column],
                errors="raise"
            )

    return prepared


def predict_prices(input_path, output_path):
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Входной файл не найден: {input_path}"
        )

    model, metadata = load_model()

    data = pd.read_csv(input_path)

    if data.empty:
        raise ValueError(
            "Входной файл не содержит объектов."
        )

    prepared_data = prepare_input(
        data,
        metadata
    )

    predictions = model.predict(prepared_data)

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Обнаружены некорректные предсказания."
        )

    results = data.copy()

    results["predicted_price"] = np.round(
        predictions,
        2
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        output_path,
        index=False
    )

    print(f"Модель: {metadata['model']}")
    print(f"Количество объектов: {len(results)}")

    print("\nПрогнозируемая стоимость недвижимости:")

    for index, price in enumerate(
        predictions,
        start=1
    ):
        print(f"Объект {index}: ${price:,.2f}")

    print(f"\nРезультаты сохранены: {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Прогнозирование стоимости недвижимости"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Путь к входному CSV-файлу"
    )

    parser.add_argument(
        "--output",
        default="reports/final/predictions.csv",
        help="Путь для сохранения прогнозов"
    )

    args = parser.parse_args()

    predict_prices(
        args.input,
        args.output
    )


if __name__ == "__main__":
    main()
