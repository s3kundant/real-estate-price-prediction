
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_loader import load_split_data
from feature_engineering import add_features
from metrics import calculate_metrics, build_cv
from model_registry import build_models
from predict import load_model, prepare_input


class TestRealEstateProject(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        (
            cls.X_train,
            cls.X_test,
            cls.y_train,
            cls.y_test
        ) = load_split_data()

    def test_dataset_size(self):
        self.assertEqual(len(self.X_train), 1168)
        self.assertEqual(len(self.X_test), 292)

    def test_data_split(self):
        self.assertEqual(
            len(
                self.X_train.index.intersection(
                    self.X_test.index
                )
            ),
            0
        )

        self.assertTrue(
            self.X_train.index.equals(
                self.y_train.index
            )
        )

        self.assertTrue(
            self.X_test.index.equals(
                self.y_test.index
            )
        )

    def test_target_column(self):
        self.assertNotIn(
            "SalePrice",
            self.X_train.columns
        )

        self.assertTrue(
            np.isfinite(self.y_train).all()
        )

    def test_feature_engineering(self):
        original = self.X_train.head(10).copy()

        transformed = add_features(original)

        self.assertEqual(
            len(transformed.columns),
            len(original.columns) + 16
        )

        self.assertIn("HouseAge", transformed.columns)
        self.assertIn("TotalSF", transformed.columns)
        self.assertIn("TotalBathrooms", transformed.columns)
        self.assertNotIn("HouseAge", original.columns)

        self.assertEqual(
            len(original),
            len(transformed)
        )

    def test_metrics(self):
        actual = np.array([100, 200, 300])
        predicted = np.array([110, 180, 310])

        metrics = calculate_metrics(
            actual,
            predicted
        )

        self.assertAlmostEqual(
            metrics["MAE"],
            40 / 3
        )

        self.assertAlmostEqual(
            metrics["RMSE"],
            np.sqrt(200)
        )

        self.assertAlmostEqual(
            metrics["R2"],
            0.97
        )

    def test_cross_validation(self):
        cv = build_cv()

        splits = list(
            cv.split(self.X_train)
        )

        self.assertEqual(len(splits), 5)

        validation_indices = []

        for train_indices, val_indices in splits:
            self.assertEqual(
                len(
                    np.intersect1d(
                        train_indices,
                        val_indices
                    )
                ),
                0
            )

            validation_indices.extend(val_indices)

        np.testing.assert_array_equal(
            np.sort(validation_indices),
            np.arange(len(self.X_train))
        )

    def test_model_registry(self):
        models = build_models(self.X_train)

        self.assertEqual(
            set(models),
            {
                "Baseline",
                "Linear Regression",
                "Random Forest",
                "CatBoost"
            }
        )

        for name, model in models.items():
            with self.subTest(model=name):
                cloned = clone(model)

                self.assertIsNot(
                    cloned,
                    model
                )

    def test_input_validation(self):
        _, metadata = load_model()

        data = self.X_train.head(5).copy()

        prepared = prepare_input(
            data,
            metadata
        )

        self.assertEqual(
            prepared.columns.tolist(),
            metadata["feature_names"]
        )

        incomplete = data.drop(
            columns=[metadata["feature_names"][0]]
        )

        with self.assertRaises(ValueError):
            prepare_input(
                incomplete,
                metadata
            )

    def test_saved_model_predictions(self):
        model, metadata = load_model()

        input_path = (
            PROJECT_ROOT
            / "reports"
            / "final"
            / "example_input.csv"
        )

        expected_path = (
            PROJECT_ROOT
            / "reports"
            / "final"
            / "example_predictions.csv"
        )

        data = pd.read_csv(input_path)

        prepared = prepare_input(
            data,
            metadata
        )

        predictions = model.predict(prepared)

        self.assertEqual(
            len(predictions),
            len(data)
        )

        self.assertTrue(
            np.isfinite(predictions).all()
        )

        expected = pd.read_csv(expected_path)

        np.testing.assert_allclose(
            predictions,
            expected["predicted_price"].to_numpy(),
            rtol=0,
            atol=0.01
        )


if __name__ == "__main__":
    unittest.main()
