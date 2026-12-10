import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from azure.core.exceptions import ResourceNotFoundError

from demo_tools import DemoTools
from regression.train import _log_remote, main, train


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(__file__).parent / f".regression-test-{uuid4().hex}"
        self.directory.mkdir()
        self.addCleanup(shutil.rmtree, self.directory)
        self.enterContext(
            patch.dict(
                "os.environ",
                {"MLFLOW_TRACKING_URI": (self.directory / "tracking").resolve().as_uri()},
            )
        )
        rng = np.random.default_rng(42)
        amount = rng.normal(size=60)
        category = np.where(np.arange(60) % 2, "blue", "red")
        self.frame = pd.DataFrame(
            {
                "amount": amount,
                "category": category,
                "target": 4 * amount + (category == "blue") * 3 + 10,
            }
        )
        self.csv = self.directory / "data.csv"
        self.frame.to_csv(self.csv, index=False)
        self.model = self.directory / "model"
        self.metrics = self.directory / "metrics"

    def fit(self, data=None, target="target", features="", test_size=0.2):
        return train(
            self.csv if data is None else data,
            target, features, test_size, 42, self.model, self.metrics,
        )

    def test_train_save_reload_predict_and_baseline(self):
        with patch("mlflow.start_run") as start_run:
            metrics = self.fit(data=self.directory)
        start_run.assert_not_called()
        model = mlflow.sklearn.load_model(str(self.model))
        pyfunc = mlflow.pyfunc.load_model(str(self.model))
        x_train, x_test, y_train, y_test = train_test_split(
            self.frame.drop(columns="target"), self.frame.target,
            test_size=0.2, random_state=42,
        )
        baseline = np.full(len(y_test), y_train.mean())
        self.assertAlmostEqual(metrics["baseline_mae"], mean_absolute_error(y_test, baseline))
        self.assertAlmostEqual(
            metrics["baseline_rmse"], np.sqrt(mean_squared_error(y_test, baseline))
        )
        self.assertAlmostEqual(metrics["baseline_r2"], r2_score(y_test, baseline))
        self.assertLess(metrics["mae"], metrics["baseline_mae"])
        self.assertLess(metrics["mae"], 1e-10)
        self.assertEqual(metrics["train_rows"], 48)
        self.assertEqual(metrics["test_rows"], 12)
        self.assertEqual(metrics["target_column"], "target")
        self.assertEqual(metrics["feature_columns"], ["amount", "category"])
        self.assertEqual(metrics["random_state"], 42)
        self.assertEqual(metrics["test_size"], 0.2)
        saved = json.loads((self.metrics / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, metrics)
        request = json.loads(
            (self.metrics / "sample_request.json").read_text(encoding="utf-8")
        )["input_data"]
        sample = pd.DataFrame(**request)
        self.assertEqual(request["index"], x_test.head(5).index.tolist())
        self.assertEqual(request["columns"], ["amount", "category"])
        np.testing.assert_allclose(pyfunc.predict(sample), model.predict(x_test.head(5)))
        unknown = pd.DataFrame({"amount": [1.0, np.nan], "category": ["new", None]})
        self.assertTrue(np.isfinite(model.predict(unknown)).all())
        imputer = model["preprocess"].named_transformers_["categorical"]["imputer"]
        missing = pd.DataFrame({"category": [None, np.nan, pd.NA]})
        self.assertTrue((imputer.transform(missing) == imputer.statistics_[0]).all())
        signature = mlflow.models.Model.load(str(self.model / "MLmodel")).signature
        self.assertIsNotNone(signature)
        self.assertTrue((self.model / "input_example.json").is_file())
        requirements = (self.model / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("scikit-learn==", requirements)
        self.assertIn("pandas==", requirements)
        self.assertIn("azureml-inference-server-http==1.6.1", requirements)
        self.assertIn("azureml-ai-monitoring==1.0.0", requirements)
        second = train(
            self.csv, "target", "", 0.2, 42,
            self.directory / "second-model", self.directory / "second-metrics",
        )
        self.assertEqual(second, metrics)

    def test_preprocessing_is_fitted_only_on_training_rows(self):
        frame = self.frame.copy()
        train_indices, test_indices = train_test_split(
            frame.index, test_size=0.2, random_state=42
        )
        frame.loc[test_indices, "amount"] = 1000000.0
        frame.loc[test_indices, "category"] = "held-out-only"
        frame.loc[train_indices[0], "amount"] = np.nan
        frame.loc[train_indices[1], "category"] = None
        self.fit(data=frame)
        preprocessing = mlflow.sklearn.load_model(str(self.model))["preprocess"]
        self.assertAlmostEqual(
            preprocessing.named_transformers_["numeric"].statistics_[0],
            frame.loc[train_indices, "amount"].median(),
        )
        categories = preprocessing.named_transformers_["categorical"]["encoder"].categories_[0]
        self.assertNotIn("held-out-only", categories)
        mode = preprocessing.named_transformers_["categorical"]["imputer"].statistics_[0]
        self.assertEqual(mode, frame.loc[train_indices, "category"].mode()[0])

    def test_generated_demo_csv_trains_and_scores_with_mlflow(self):
        client = Mock()
        client.data.get.side_effect = ResourceNotFoundError("new asset")

        def capture_upload(asset):
            shutil.copyfile(asset.path, self.csv)
            return SimpleNamespace(name=asset.name, version=asset.version, id="azureml:housing:1")

        client.data.create_or_update.side_effect = capture_upload
        tools = DemoTools(client, Mock(), "sub", "rg", "ws")
        dataset = tools.create_demo_dataset(confirm=True)
        metrics = self.fit(target=dataset["target_column"])
        self.assertLess(metrics["rmse"], metrics["baseline_rmse"])
        self.assertGreater(metrics["r2"], 0.95)
        model = mlflow.pyfunc.load_model(str(self.model))
        request = pd.DataFrame(**dataset["sample_request"]["input_data"])
        predictions = model.predict(request)
        self.assertEqual(len(predictions), 1)
        self.assertTrue(np.isfinite(predictions).all())
        batch = pd.read_csv(self.csv).drop(columns="price")
        self.assertTrue(np.isfinite(model.predict(batch)).all())

    def test_invalid_targets_features_and_split(self):
        for bad_target in ("missing",):
            with self.subTest(target=bad_target), self.assertRaises(ValueError):
                self.fit(target=bad_target)
        for value in (np.nan, np.inf, -np.inf, "not-a-number"):
            frame = self.frame.copy()
            frame["target"] = frame["target"].astype(object)
            frame.loc[0, "target"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite numeric"):
                self.fit(data=frame)
        for features in ("target", "amount,target", "missing", "amount,amount", "amount,"):
            with self.subTest(features=features), self.assertRaises(ValueError):
                self.fit(features=features)
        for size in (0, 1, -0.1, np.nan, np.inf, 0.01, 0.99):
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.fit(test_size=size)
        with self.assertRaisesRegex(ValueError, "at least 10"):
            self.fit(data=self.frame.head(9))
        with self.assertRaises(ValueError):
            self.fit(data=self.frame[["target"]])
        self.assertFalse(self.model.exists())

    def test_folder_requires_exactly_one_csv(self):
        empty = self.directory / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "exactly one CSV"):
            self.fit(data=empty)
        self.frame.to_csv(self.directory / "second.csv", index=False)
        with self.assertRaisesRegex(ValueError, "exactly one CSV"):
            self.fit(data=self.directory)

    def test_csv_duplicate_headers_are_rejected_before_pandas_renames_them(self):
        self.csv.write_text("amount,amount,target\n1,2,3\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unique column"):
            self.fit()

    def test_nonfinite_metrics_are_rejected_without_writing_outputs(self):
        with patch("regression.train.r2_score", return_value=float("nan")):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                self.fit()
        self.assertFalse(self.model.exists())
        self.assertFalse(self.metrics.exists())

    def test_explicit_feature_selection_and_cli_contract(self):
        with patch("regression.train._log_remote") as log_remote:
            main(
                [
                    "--data", str(self.csv), "--target", "target",
                    "--features", " amount ", "--test-size", "0.3",
                    "--random-state", "7", "--model-output", str(self.model),
                    "--metrics-output", str(self.metrics),
                ]
            )
        metrics = json.loads((self.metrics / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["feature_columns"], ["amount"])
        self.assertEqual(metrics["random_state"], 7)
        self.assertEqual(metrics["test_rows"], 18)
        log_remote.assert_called_once_with(metrics, str(self.metrics))

    def test_tracking_is_remote_only(self):
        with patch.dict("os.environ", {}, clear=True), patch("mlflow.start_run") as start:
            _log_remote({}, self.metrics)
        start.assert_not_called()
        with patch.dict(
            "os.environ",
            {"AZUREML_RUN_ID": "remote", "MLFLOW_TRACKING_URI": "file:uncontrolled"},
            clear=True,
        ), self.assertRaisesRegex(ValueError, "Azure ML"):
            _log_remote({}, self.metrics)
        metrics = dict(
            mae=1, rmse=1, r2=0.5, baseline_mae=2, baseline_rmse=2, baseline_r2=0,
            train_rows=48, test_rows=12, target_column="target",
            feature_columns=["amount"], random_state=42, test_size=0.2,
        )
        with patch.dict(
            "os.environ",
            {"AZUREML_RUN_ID": "remote"},
            clear=True,
        ), patch("mlflow.get_tracking_uri", return_value="azureml://tracking"), patch(
            "mlflow.set_tracking_uri"
        ) as uri, patch("mlflow.start_run") as start, patch(
            "mlflow.log_metrics"
        ) as log_metrics, patch("mlflow.log_params") as log_params, patch(
            "mlflow.log_artifacts"
        ):
            _log_remote(metrics, self.metrics)
        uri.assert_called_once_with("azureml://tracking")
        start.assert_not_called()
        self.assertEqual(log_metrics.call_args.args[0]["baseline_mae"], 2)
        self.assertEqual(log_params.call_args.args[0]["target_column"], "target")


if __name__ == "__main__":
    unittest.main()
