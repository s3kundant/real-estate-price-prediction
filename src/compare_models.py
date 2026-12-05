
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data_loader import PROJECT_ROOT, load_split_data
from metrics import evaluate_cv_folds, summarize_cv
from model_registry import build_models
from tune_models import build_ridge_model


def load_best_params(model_name):
    filename = (
        model_name.lower().replace(" ", "_")
        + "_best_params.json"
    )

    path = PROJECT_ROOT / "reports" / "tuning" / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Файл параметров не найден: {path}. "
            "Запустите python src/tune_models.py"
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def build_comparison_models(X):
    models = build_models(X)

    ridge = build_ridge_model()
    ridge.set_params(**load_best_params("Ridge"))

    tuned_models = build_models(X)

    random_forest = tuned_models["Random Forest"]
    random_forest.set_params(
        **load_best_params("Random Forest")
    )

    catboost = tuned_models["CatBoost"]
    catboost.set_params(
        **load_best_params("CatBoost")
    )

    models["Ridge"] = ridge
    models["Random Forest Tuned"] = random_forest
    models["CatBoost Tuned"] = catboost

    return models


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


def create_comparison_plots(results, fold_results, reports_path):
    sns.set_theme(style="whitegrid")

    metrics = [
        ("MAE", "Средняя абсолютная ошибка, USD"),
        ("RMSE", "Среднеквадратичная ошибка, USD"),
        ("R2", "Коэффициент детерминации")
    ]

    for metric, label in metrics:
        ordered = results.sort_values(
            f"{metric}_mean",
            ascending=metric != "R2"
        )

        fig, ax = plt.subplots(figsize=(12, 7))

        ax.barh(
            ordered["model"],
            ordered[f"{metric}_mean"],
            xerr=ordered[f"{metric}_std"],
            capsize=4
        )

        ax.invert_yaxis()
        ax.set_title(f"Сравнение моделей по {metric}")
        ax.set_xlabel(label)
        ax.set_ylabel("Модель")

        save_plot(
            fig,
            reports_path / f"{metric.lower()}_comparison.png"
        )

    fig, ax = plt.subplots(figsize=(13, 7))

    sns.boxplot(
        data=fold_results,
        x="MAE",
        y="model",
        order=results["model"].tolist(),
        ax=ax
    )

    sns.stripplot(
        data=fold_results,
        x="MAE",
        y="model",
        order=results["model"].tolist(),
        color="black",
        alpha=0.6,
        ax=ax
    )

    ax.set_title("Распределение MAE по разбиениям")
    ax.set_xlabel("MAE, USD")
    ax.set_ylabel("Модель")

    save_plot(
        fig,
        reports_path / "mae_stability.png"
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.barplot(
        data=results,
        x="fit_time_mean",
        y="model",
        ax=ax
    )

    ax.set_title("Сравнение времени обучения моделей")
    ax.set_xlabel("Среднее время обучения, секунды")
    ax.set_ylabel("Модель")

    save_plot(
        fig,
        reports_path / "training_time_comparison.png"
    )


def compare_models():
    reports_path = PROJECT_ROOT / "reports" / "comparison"
    reports_path.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = load_split_data()

    models = build_comparison_models(X_train)

    summaries = []
    all_fold_results = []

    print("Начато итоговое сравнение моделей.")
    print(f"Количество моделей: {len(models)}")

    for index, (name, model) in enumerate(
        models.items(),
        start=1
    ):
        print(
            f"\n[{index}/{len(models)}] Оценка модели: {name}",
            flush=True
        )

        folds = evaluate_cv_folds(
            model,
            X_train,
            y_train
        )

        folds.insert(0, "model", name)

        summary = summarize_cv(folds)

        assert np.isfinite(list(summary.values())).all()

        summaries.append({
            "model": name,
            **summary,
            "fit_time_mean": float(
                folds["fit_time"].mean()
            )
        })

        all_fold_results.append(folds)

        print(f"MAE: ${summary['MAE_mean']:,.2f}")
        print(f"RMSE: ${summary['RMSE_mean']:,.2f}")
        print(f"R2: {summary['R2_mean']:.4f}")

    results = pd.DataFrame(summaries)

    results = results.sort_values(
        "MAE_mean"
    ).reset_index(drop=True)

    results.insert(
        0,
        "rank",
        np.arange(1, len(results) + 1)
    )

    baseline_mae = float(
        results.loc[
            results["model"] == "Baseline",
            "MAE_mean"
        ].iloc[0]
    )

    if baseline_mae > 0:
        results["MAE_improvement_percent"] = (
            (baseline_mae - results["MAE_mean"])
            / baseline_mae
            * 100
        )
    else:
        results["MAE_improvement_percent"] = np.nan

    fold_results = pd.concat(
        all_fold_results,
        ignore_index=True
    )

    results.to_csv(
        reports_path / "models_comparison.csv",
        index=False
    )

    fold_results.to_csv(
        reports_path / "comparison_fold_results.csv",
        index=False
    )

    optimization_results = []

    pairs = [
        ("Linear Regression", "Ridge"),
        ("Random Forest", "Random Forest Tuned"),
        ("CatBoost", "CatBoost Tuned")
    ]

    for original, optimized in pairs:
        original_mae = float(
            results.loc[
                results["model"] == original,
                "MAE_mean"
            ].iloc[0]
        )

        optimized_mae = float(
            results.loc[
                results["model"] == optimized,
                "MAE_mean"
            ].iloc[0]
        )

        improvement = (
            (original_mae - optimized_mae)
            / original_mae * 100
            if original_mae > 0
            else np.nan
        )

        optimization_results.append({
            "original_model": original,
            "optimized_model": optimized,
            "original_MAE": original_mae,
            "optimized_MAE": optimized_mae,
            "improvement_percent": improvement
        })

    optimization_df = pd.DataFrame(
        optimization_results
    )

    optimization_df.to_csv(
        reports_path / "optimization_comparison.csv",
        index=False
    )

    best_model = results.iloc[0]

    best_model_info = {
        "model": str(best_model["model"]),
        "MAE": float(best_model["MAE_mean"]),
        "RMSE": float(best_model["RMSE_mean"]),
        "R2": float(best_model["R2_mean"])
    }

    with open(
        reports_path / "best_model.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            best_model_info,
            file,
            ensure_ascii=False,
            indent=4
        )

    create_comparison_plots(
        results,
        fold_results,
        reports_path
    )

    print("\nИтоговое сравнение моделей:")

    print(
        results[
            [
                "rank",
                "model",
                "MAE_mean",
                "RMSE_mean",
                "R2_mean",
                "MAE_improvement_percent"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nРезультаты оптимизации:")
    print(
        optimization_df.round(4).to_string(index=False)
    )

    print("\nЛучшая модель:")
    print(f"Название: {best_model_info['model']}")
    print(f"MAE: ${best_model_info['MAE']:,.2f}")
    print(f"RMSE: ${best_model_info['RMSE']:,.2f}")
    print(f"R2: {best_model_info['R2']:.4f}")

    print(f"\nРезультаты сохранены в: {reports_path}")
    print("Сравнение моделей успешно завершено.")


if __name__ == "__main__":
    compare_models()
