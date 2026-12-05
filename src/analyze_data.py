
from pathlib import Path
from io import StringIO

import pandas as pd
from sklearn.model_selection import train_test_split


def analyze_data():
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "raw" / "ames_housing.csv"
    reports_path = project_root / "reports" / "eda"

    reports_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42
    )

    print("Размер исходного датасета:")
    print(df.shape)

    print("\nРазмер обучающей выборки:")
    print(train_df.shape)

    print("\nРазмер тестовой выборки:")
    print(test_df.shape)

    print("\nПервые пять строк обучающей выборки:")
    print(train_df.head())

    print("\nИнформация о данных:")
    train_df.info()

    print("\nКоличество дубликатов:")
    print(train_df.duplicated().sum())

    missing_values = pd.DataFrame({
        "column": train_df.columns,
        "missing_count": train_df.isnull().sum().values,
        "missing_percent": (
            train_df.isnull().mean().values * 100
        ).round(2)
    })

    missing_values = missing_values.sort_values(
        by="missing_percent",
        ascending=False
    )

    print("\nСтолбцы с пропущенными значениями:")
    print(
        missing_values[
            missing_values["missing_count"] > 0
        ].to_string(index=False)
    )

    numeric_statistics = train_df.describe().T

    categorical_statistics = train_df.describe(
        include=["object", "category", "string"]
    ).T

    columns_summary = pd.DataFrame({
        "column": train_df.columns,
        "dtype": train_df.dtypes.astype(str).values,
        "unique_count": train_df.nunique().values
    })

    target_statistics = train_df["SalePrice"].describe()

    print("\nСтатистика целевой переменной:")
    print(target_statistics)

    missing_values.to_csv(
        reports_path / "missing_values.csv",
        index=False
    )

    numeric_statistics.to_csv(
        reports_path / "numeric_statistics.csv"
    )

    categorical_statistics.to_csv(
        reports_path / "categorical_statistics.csv"
    )

    columns_summary.to_csv(
        reports_path / "columns_summary.csv",
        index=False
    )

    target_statistics.to_csv(
        reports_path / "target_statistics.csv",
        header=["value"]
    )

    buffer = StringIO()
    train_df.info(buf=buffer)

    with open(
        reports_path / "dataset_info.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(f"Dataset shape: {df.shape}\n")
        file.write(f"Train shape: {train_df.shape}\n")
        file.write(f"Test shape: {test_df.shape}\n")
        file.write(f"Duplicates: {train_df.duplicated().sum()}\n\n")
        file.write(buffer.getvalue())

    print(f"\nОтчёты сохранены в: {reports_path}")


if __name__ == "__main__":
    analyze_data()
