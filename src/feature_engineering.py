
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer

from preprocessing import build_preprocessor


def add_features(X):
    df = X.copy()

    df["HouseAge"] = (
        df["YrSold"] - df["YearBuilt"]
    ).clip(lower=0)

    df["RemodelAge"] = (
        df["YrSold"] - df["YearRemodAdd"]
    ).clip(lower=0)

    garage_age = df["YrSold"] - df["GarageYrBlt"]
    df["GarageAge"] = garage_age.where(garage_age >= 0)

    df["TotalSF"] = (
        df["TotalBsmtSF"]
        + df["1stFlrSF"]
        + df["2ndFlrSF"]
    )

    df["TotalBathrooms"] = (
        df["FullBath"]
        + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"]
        + 0.5 * df["BsmtHalfBath"]
    )

    df["TotalPorchSF"] = (
        df["OpenPorchSF"]
        + df["EnclosedPorch"]
        + df["3SsnPorch"]
        + df["ScreenPorch"]
    )

    df["TotalOutdoorSF"] = (
        df["TotalPorchSF"]
        + df["WoodDeckSF"]
    )

    binary_features = {
        "HasGarage": "GarageCars",
        "HasBasement": "TotalBsmtSF",
        "HasFireplace": "Fireplaces",
        "HasPool": "PoolArea",
        "HasSecondFloor": "2ndFlrSF"
    }

    for feature, source in binary_features.items():
        df[feature] = (
            df[source]
            .gt(0)
            .astype(float)
            .where(df[source].notna())
        )

    df["IsRemodeled"] = (
        df["YearRemodAdd"]
        .gt(df["YearBuilt"])
        .astype(float)
        .where(
            df["YearRemodAdd"].notna()
            & df["YearBuilt"].notna()
        )
    )

    df["IsNewHouse"] = (
        df["YrSold"]
        .eq(df["YearBuilt"])
        .astype(float)
        .where(
            df["YrSold"].notna()
            & df["YearBuilt"].notna()
        )
    )

    df["QualityAreaInteraction"] = (
        df["OverallQual"] * df["GrLivArea"]
    )

    df["QualityConditionInteraction"] = (
        df["OverallQual"] * df["OverallCond"]
    )

    return df


def build_feature_transformer():
    return FunctionTransformer(
        add_features,
        validate=False
    )


def main():
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "raw" / "ames_housing.csv"
    reports_path = project_root / "reports" / "features"

    reports_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    X = df.drop(columns=["SalePrice", "Id"], errors="ignore")
    y = df["SalePrice"]

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    transformer = build_feature_transformer()

    X_train_extended = transformer.fit_transform(X_train)

    new_features = [
        column
        for column in X_train_extended.columns
        if column not in X_train.columns
    ]

    assert len(new_features) == 16
    assert len(X_train_extended) == len(X_train)
    assert X_train_extended.index.equals(X_train.index)
    assert X_train_extended.columns.is_unique
    assert "SalePrice" not in X_train_extended.columns

    feature_statistics = (
        X_train_extended[new_features]
        .describe()
        .T
    )

    feature_statistics.to_csv(
        reports_path / "engineered_features_statistics.csv"
    )

    feature_summary = pd.DataFrame({
        "feature": new_features,
        "dtype": [
            str(X_train_extended[column].dtype)
            for column in new_features
        ],
        "missing_count": [
            X_train_extended[column].isna().sum()
            for column in new_features
        ],
        "unique_count": [
            X_train_extended[column].nunique()
            for column in new_features
        ]
    })

    feature_summary.to_csv(
        reports_path / "engineered_features_summary.csv",
        index=False
    )

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(
        X_train_extended
    )

    assert X_train_processed.shape[0] == len(y_train)
    assert np.isfinite(X_train_processed).all()

    print("Генерация признаков успешно завершена.")

    print(f"\nРазмер исходной выборки: {X_train.shape}")
    print(f"Размер расширенной выборки: {X_train_extended.shape}")
    print(f"Количество новых признаков: {len(new_features)}")

    print("\nНовые признаки:")

    for index, feature in enumerate(new_features, start=1):
        print(f"{index}. {feature}")

    print("\nПервые пять строк новых признаков:")
    print(X_train_extended[new_features].head())

    print(f"\nРазмер после предобработки: {X_train_processed.shape}")
    print(f"Количество пропусков после предобработки: {np.isnan(X_train_processed).sum()}")

    print(f"\nОтчёты сохранены в: {reports_path}")
    print("Все проверки пройдены.")


if __name__ == "__main__":
    main()
