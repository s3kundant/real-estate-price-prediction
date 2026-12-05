
import numpy as np
from sklearn.preprocessing import FunctionTransformer


def get_categorical_columns(X):
    columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    if "MSSubClass" in X.columns and "MSSubClass" not in columns:
        columns.append("MSSubClass")

    return columns


def prepare_catboost_data(X, categorical_columns):
    df = X.copy()

    for column in categorical_columns:
        df[column] = (
            df[column]
            .astype("string")
            .fillna("Missing")
            .astype(object)
        )

    return df


def build_catboost_preprocessor(categorical_columns):
    return FunctionTransformer(
        prepare_catboost_data,
        validate=False,
        kw_args={
            "categorical_columns": categorical_columns
        }
    )
