
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor():
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(
                strategy="constant",
                fill_value="Missing",
                keep_empty_features=True
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                make_column_selector(dtype_include=np.number)
            ),
            (
                "categorical",
                categorical_pipeline,
                make_column_selector(dtype_exclude=np.number)
            )
        ],
        remainder="drop",
        sparse_threshold=0
    )

    return preprocessor


def main():
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "raw" / "ames_housing.csv"

    df = pd.read_csv(data_path)

    X = df.drop(columns=["SalePrice", "Id"], errors="ignore")
    y = df["SalePrice"]

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)

    assert X_train_processed.shape[0] == len(y_train)
    assert np.isfinite(X_train_processed).all()

    print("Предобработка данных успешно завершена.")

    print(f"\nРазмер обучающей выборки до обработки: {X_train.shape}")
    print(f"Размер после обработки: {X_train_processed.shape}")

    print(f"\nКоличество исходных признаков: {X_train.shape[1]}")
    print(f"Количество обработанных признаков: {X_train_processed.shape[1]}")

    print(f"\nКоличество пропусков до обработки: {X_train.isna().sum().sum()}")
    print(f"Количество пропусков после обработки: {np.isnan(X_train_processed).sum()}")

    print("\nПервые пять обработанных признаков:")
    print(preprocessor.get_feature_names_out()[:5])

    print("\nВсе проверки пройдены.")


if __name__ == "__main__":
    main()
