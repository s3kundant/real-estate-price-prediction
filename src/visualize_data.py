
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def visualize_data():
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "raw" / "ames_housing.csv"
    figures_path = project_root / "reports" / "figures"

    figures_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    train_df, _ = train_test_split(
        df,
        test_size=0.2,
        random_state=42
    )

    sns.set_theme(style="whitegrid", palette="deep")

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.histplot(
        data=train_df,
        x="SalePrice",
        bins=40,
        kde=True,
        ax=ax
    )

    ax.set_title("Распределение стоимости недвижимости")
    ax.set_xlabel("Стоимость, доллары США")
    ax.set_ylabel("Количество объектов")

    save_plot(
        fig,
        figures_path / "sale_price_distribution.png"
    )

    numeric_df = train_df.select_dtypes(
        include="number"
    ).drop(columns=["Id"], errors="ignore")

    correlations = numeric_df.corr()

    top_features = (
        correlations["SalePrice"]
        .abs()
        .drop("SalePrice")
        .dropna()
        .nlargest(15)
        .index
        .tolist()
    )

    selected_columns = top_features + ["SalePrice"]

    fig, ax = plt.subplots(figsize=(14, 12))

    sns.heatmap(
        correlations.loc[selected_columns, selected_columns],
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax
    )

    ax.set_title("Корреляционная матрица")

    save_plot(
        fig,
        figures_path / "correlation_matrix.png"
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.scatterplot(
        data=train_df,
        x="GrLivArea",
        y="SalePrice",
        alpha=0.6,
        ax=ax
    )

    ax.set_title("Зависимость стоимости от жилой площади")
    ax.set_xlabel("Жилая площадь, кв. футы")
    ax.set_ylabel("Стоимость, доллары США")

    save_plot(
        fig,
        figures_path / "living_area_vs_price.png"
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.boxplot(
        data=train_df,
        x="OverallQual",
        y="SalePrice",
        ax=ax
    )

    ax.set_title("Зависимость стоимости от качества недвижимости")
    ax.set_xlabel("Общее качество недвижимости")
    ax.set_ylabel("Стоимость, доллары США")

    save_plot(
        fig,
        figures_path / "quality_vs_price.png"
    )

    missing_values = (
        train_df.isna().mean() * 100
    )

    missing_values = (
        missing_values[missing_values > 0]
        .sort_values(ascending=False)
        .head(20)
    )

    fig, ax = plt.subplots(figsize=(12, 9))

    sns.barplot(
        x=missing_values.values,
        y=missing_values.index,
        ax=ax
    )

    ax.set_title("Признаки с пропущенными значениями")
    ax.set_xlabel("Доля пропущенных значений, %")
    ax.set_ylabel("Признаки")

    save_plot(
        fig,
        figures_path / "missing_values.png"
    )

    target_correlations = (
        correlations["SalePrice"]
        .loc[top_features]
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(12, 9))

    sns.barplot(
        x=target_correlations.values,
        y=target_correlations.index,
        ax=ax
    )

    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlim(-1, 1)
    ax.set_title("Корреляция признаков со стоимостью недвижимости")
    ax.set_xlabel("Коэффициент корреляции Пирсона")
    ax.set_ylabel("Признаки")

    save_plot(
        fig,
        figures_path / "target_correlations.png"
    )

    print("Визуализация данных успешно завершена.")
    print(f"Графики сохранены в: {figures_path}")


if __name__ == "__main__":
    visualize_data()
