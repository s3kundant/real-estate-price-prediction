
import numpy as np
import pandas as pd
from sklearn.base import clone

from data_loader import PROJECT_ROOT, load_split_data
from metrics import (
    CV_SPLITS,
    evaluate_cv_folds,
    summarize_cv,
    print_metrics
)
from model_registry import build_models


def run_cross_validation():
    reports_path = PROJECT_ROOT / "reports" / "metrics"

    reports_path.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = load_split_data()

    models = build_models(X_train)

    summaries = []
    all_fold_results = []

    print("Начата кросс-валидация моделей.")
    print(f"Количество моделей: {len(models)}")
    print(f"Количество обучающих объектов: {len(X_train)}")
    print(f"Количество разбиений: {CV_SPLITS}")

    for index, (model_name, model) in enumerate(
        models.items(),
        start=1
    ):
        print(
            f"\n[{index}/{len(models)}] "
            f"Обучение модели: {model_name}",
            flush=True
        )

        clone(model)

        fold_results = evaluate_cv_folds(
            model,
            X_train,
            y_train
        )

        fold_results.insert(0, "model", model_name)

        summary = summarize_cv(fold_results)

        assert len(fold_results) == CV_SPLITS
        assert np.isfinite(list(summary.values())).all()

        summaries.append({
            "model": model_name,
            **summary,
            "fit_time_mean": float(
                fold_results["fit_time"].mean()
            ),
            "fit_time_total": float(
                fold_results["fit_time"].sum()
            )
        })

        all_fold_results.append(fold_results)

        print("\nРезультаты отдельных разбиений:")

        print(
            fold_results[
                ["fold", "MAE", "RMSE", "R2", "fit_time"]
            ].round(4).to_string(index=False)
        )

        print("\nСредние метрики:")
        print_metrics(summary)

        print(f"\nМодель {model_name} успешно оценена.")

    summary_df = pd.DataFrame(summaries)

    summary_df = summary_df.sort_values(
        by="MAE_mean"
    ).reset_index(drop=True)

    summary_df.insert(
        0,
        "rank",
        np.arange(1, len(summary_df) + 1)
    )

    baseline_mae = float(
        summary_df.loc[
            summary_df["model"] == "Baseline",
            "MAE_mean"
        ].iloc[0]
    )

    if baseline_mae > 0:
        summary_df["MAE_improvement_percent"] = (
            (baseline_mae - summary_df["MAE_mean"])
            / baseline_mae
            * 100
        )
    else:
        summary_df["MAE_improvement_percent"] = np.nan

    folds_df = pd.concat(
        all_fold_results,
        ignore_index=True
    )

    assert len(folds_df) == len(models) * CV_SPLITS
    assert len(summary_df) == len(models)
    assert summary_df["model"].is_unique

    summary_df.to_csv(
        reports_path / "cv_summary.csv",
        index=False
    )

    folds_df.to_csv(
        reports_path / "cv_fold_results.csv",
        index=False
    )

    print("\nИтоговое сравнение моделей:")

    comparison_columns = [
        "rank",
        "model",
        "MAE_mean",
        "RMSE_mean",
        "R2_mean",
        "MAE_improvement_percent",
        "fit_time_mean"
    ]

    print(
        summary_df[comparison_columns]
        .round(4)
        .to_string(index=False)
    )

    best_model = summary_df.iloc[0]

    print("\nЛучшая модель по MAE на текущем этапе:")
    print(f"Модель: {best_model['model']}")
    print(f"MAE: ${best_model['MAE_mean']:,.2f}")
    print(f"RMSE: ${best_model['RMSE_mean']:,.2f}")
    print(f"R2: {best_model['R2_mean']:.4f}")

    print(f"\nРезультаты сохранены в: {reports_path}")
    print("Кросс-валидация успешно завершена.")
    print("Все проверки пройдены.")


if __name__ == "__main__":
    run_cross_validation()
