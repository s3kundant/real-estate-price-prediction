
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from catboost import CatBoostRegressor, Pool
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.dummy import DummyRegressor

from data_loader import (
    PROJECT_ROOT,
    RANDOM_STATE,
    load_split_data
)
from compare_models import build_comparison_models


def load_best_model_name():
    path = (
        PROJECT_ROOT
        / "reports"
        / "comparison"
        / "best_model.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            "Запустите python src/compare_models.py"
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)["model"]


def prepare_features(pipeline, X):
    feature_transformer = pipeline.named_steps[
        "feature_engineering"
    ]

    preprocessor = pipeline.named_steps[
        "preprocessing"
    ]

    extended = feature_transformer.transform(X)

    transformed = preprocessor.transform(extended)

    if isinstance(transformed, pd.DataFrame):
        return transformed

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()

    return pd.DataFrame(
        transformed,
        columns=feature_names,
        index=X.index
    )


def calculate_shap_values(model, background, samples):
    if isinstance(model, CatBoostRegressor):
        pool = Pool(
            data=samples,
            cat_features=model.get_cat_feature_indices()
        )

        raw_values = model.get_feature_importance(
            data=pool,
            type="ShapValues"
        )

        return shap.Explanation(
            values=raw_values[:, :-1],
            base_values=raw_values[:, -1],
            data=samples.to_numpy(),
            feature_names=samples.columns.tolist()
        )

    if isinstance(model, RandomForestRegressor):
        explainer = shap.TreeExplainer(model)

        return explainer(samples)

    if isinstance(model, (LinearRegression, Ridge)):
        masker = shap.maskers.Independent(
            background,
            max_samples=100
        )

        explainer = shap.LinearExplainer(
            model,
            masker
        )

        return explainer(samples)

    if isinstance(model, DummyRegressor):
        return shap.Explanation(
            values=np.zeros(samples.shape),
            base_values=model.predict(samples),
            data=samples.to_numpy(),
            feature_names=samples.columns.tolist()
        )

    raise ValueError(
        f"Неподдерживаемая модель: {type(model).__name__}"
    )


def save_current_plot(path):
    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")


def create_shap_plots(
    explanation,
    samples,
    reports_path
):
    shap.plots.bar(
        explanation,
        max_display=20,
        show=False
    )

    plt.title("Глобальная значимость признаков")

    save_current_plot(
        reports_path / "shap_feature_importance.png"
    )

    shap.plots.beeswarm(
        explanation,
        max_display=20,
        show=False
    )

    plt.title("Распределение вкладов признаков")

    save_current_plot(
        reports_path / "shap_summary.png"
    )

    shap.plots.waterfall(
        explanation[0],
        max_display=15,
        show=False
    )

    save_current_plot(
        reports_path / "shap_waterfall.png"
    )

    importance = np.abs(
        explanation.values
    ).mean(axis=0)

    numeric_columns = samples.select_dtypes(
        include="number"
    ).columns

    numeric_indices = [
        index
        for index, name in enumerate(samples.columns)
        if name in numeric_columns
    ]

    if numeric_indices:
        best_index = max(
            numeric_indices,
            key=lambda index: importance[index]
        )

        shap.plots.scatter(
            explanation[:, best_index],
            show=False
        )

        save_current_plot(
            reports_path / "shap_dependence.png"
        )


def explain_model():
    reports_path = PROJECT_ROOT / "reports" / "shap"

    reports_path.mkdir(
        parents=True,
        exist_ok=True
    )

    X_train, _, y_train, _ = load_split_data()

    best_model_name = load_best_model_name()

    models = build_comparison_models(X_train)

    if best_model_name not in models:
        raise ValueError(
            f"Модель не найдена: {best_model_name}"
        )

    pipeline = models[best_model_name]

    print(f"Выбранная модель: {best_model_name}")

    print(
        "Обучение модели...",
        flush=True
    )

    pipeline.fit(X_train, y_train)

    sample_size = min(200, len(X_train))

    X_sample = X_train.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    if isinstance(pipeline, DummyRegressor):
        background = X_train
        samples = X_sample
        model = pipeline
    else:
        background = prepare_features(
            pipeline,
            X_train
        )

        samples = prepare_features(
            pipeline,
            X_sample
        )

        model = pipeline.named_steps["model"]

    print(
        f"Количество анализируемых объектов: "
        f"{len(samples)}"
    )

    print(
        "Расчёт SHAP-значений...",
        flush=True
    )

    explanation = calculate_shap_values(
        model,
        background,
        samples
    )

    predictions = pipeline.predict(X_sample)

    reconstructed_predictions = (
        np.asarray(explanation.base_values).reshape(-1)
        + explanation.values.sum(axis=1)
    )

    assert np.isfinite(explanation.values).all()

    assert np.allclose(
        predictions,
        reconstructed_predictions,
        rtol=1e-4,
        atol=0.1
    )

    importance = pd.DataFrame({
        "feature": explanation.feature_names,
        "mean_abs_shap": np.abs(
            explanation.values
        ).mean(axis=0)
    })

    importance = importance.sort_values(
        "mean_abs_shap",
        ascending=False
    ).reset_index(drop=True)

    importance.insert(
        0,
        "rank",
        np.arange(1, len(importance) + 1)
    )

    importance.to_csv(
        reports_path / "shap_feature_importance.csv",
        index=False
    )

    local_explanation = pd.DataFrame({
        "feature": explanation.feature_names,
        "feature_value": samples.iloc[0].to_numpy(),
        "shap_value": explanation.values[0]
    })

    local_explanation["absolute_shap"] = (
        local_explanation["shap_value"].abs()
    )

    local_explanation = local_explanation.sort_values(
        "absolute_shap",
        ascending=False
    )

    local_explanation.to_csv(
        reports_path / "local_explanation.csv",
        index=False
    )

    example_info = {
        "model": best_model_name,
        "actual_price": float(
            y_train.loc[X_sample.index[0]]
        ),
        "predicted_price": float(predictions[0]),
        "base_value": float(
            np.asarray(
                explanation.base_values
            ).reshape(-1)[0]
        ),
        "shap_sum": float(
            explanation.values[0].sum()
        )
    }

    with open(
        reports_path / "prediction_explanation.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            example_info,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(
        "Построение графиков...",
        flush=True
    )

    create_shap_plots(
        explanation,
        samples,
        reports_path
    )

    print("\nТоп-15 наиболее значимых признаков:")

    print(
        importance.head(15)
        .round(4)
        .to_string(index=False)
    )

    print("\nИнтерпретация отдельного предсказания:")

    print(
        f"Фактическая стоимость: "
        f"${example_info['actual_price']:,.2f}"
    )

    print(
        f"Предсказанная стоимость: "
        f"${example_info['predicted_price']:,.2f}"
    )

    print(
        f"Базовое значение модели: "
        f"${example_info['base_value']:,.2f}"
    )

    print(
        f"Суммарный вклад признаков: "
        f"${example_info['shap_sum']:,.2f}"
    )

    print(f"\nРезультаты сохранены в: {reports_path}")
    print("SHAP-анализ успешно завершён.")
    print("Все проверки пройдены.")


if __name__ == "__main__":
    explain_model()
