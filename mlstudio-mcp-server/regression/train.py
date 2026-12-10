"""Train a portable CPU regression model from one tabular CSV."""

import argparse
from collections.abc import Sequence
import csv
from importlib.metadata import version
import json
import math
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def _read_data(data: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    path = Path(data)
    if path.is_dir():
        files = sorted(
            file for file in path.rglob("*")
            if file.is_file() and file.suffix.lower() == ".csv"
        )
        if len(files) != 1:
            raise ValueError("The data folder must contain exactly one CSV file.")
        path = files[0]
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError("Data must be a CSV file or a folder containing exactly one CSV.")
    with path.open(encoding="utf-8-sig", newline="") as file:
        header = next(csv.reader(file), [])
    if not header or any(not name for name in header) or len(header) != len(set(header)):
        raise ValueError("The CSV must have a nonempty header with unique column names.")
    return pd.read_csv(path)


def train(
    data: str | Path | pd.DataFrame,
    target: str,
    features: str | Sequence[str] | None = "",
    test_size: float = 0.2,
    random_state: int = 42,
    model_output: str | Path = "model",
    metrics_output: str | Path = "metrics",
) -> dict:
    """Fit on the training split only; save a model, metrics and held-out request.

    This function never starts an MLflow run or writes to a tracking server.
    """
    frame = _read_data(data)
    if frame.columns.has_duplicates:
        raise ValueError("Data must have unique column names.")
    if target not in frame.columns:
        raise ValueError(f"Unknown target column: {target}")
    if len(frame) < 10:
        raise ValueError("Training requires at least 10 rows.")
    if not math.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size must be finite and between 0 and 1.")
    test_rows = math.ceil(len(frame) * test_size)
    if test_rows < 2 or len(frame) - test_rows < 2:
        raise ValueError("The split must leave at least 2 test rows and 2 training rows.")
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError("random_state must be an integer.")
    if not 0 <= random_state < 2**32:
        raise ValueError("random_state must be between 0 and 2**32 - 1.")

    if features is None or (isinstance(features, str) and not features.strip()):
        columns = [column for column in frame.columns if column != target]
    elif isinstance(features, str):
        columns = [column.strip() for column in features.split(",")]
    else:
        columns = list(features)
    if not columns or any(not isinstance(column, str) or not column for column in columns):
        raise ValueError("Provide at least one non-empty feature column.")
    if len(set(columns)) != len(columns):
        raise ValueError("Duplicate feature columns are not allowed.")
    if target in columns:
        raise ValueError("The target column cannot be a feature.")
    unknown = [column for column in columns if column not in frame.columns]
    if unknown:
        raise ValueError(f"Unknown feature columns: {unknown}")

    try:
        y = pd.to_numeric(frame[target], errors="raise").astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError("The target must contain only finite numeric values.") from error
    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("The target must contain only finite numeric values.")

    x = frame.loc[:, columns].copy()
    numeric = x.select_dtypes(include=np.number).columns.tolist()
    categorical = [column for column in columns if column not in numeric]
    # Float inputs permit missing numeric values in the saved MLflow schema.
    for column in numeric:
        x[column] = x[column].astype(float)
        if np.isinf(x[column].to_numpy()).any():
            raise ValueError(f"Feature column {column} contains infinite values.")
    for column in categorical:
        x[column] = x[column].astype(object).where(x[column].notna(), np.nan)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                missing_values=pd.NA,
                                strategy="most_frequent",
                                keep_empty_features=True,
                            ),
                        ),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        sparse_threshold=0,
    )
    model = Pipeline([("preprocess", preprocess), ("regressor", LinearRegression())])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    baseline = DummyRegressor(strategy="mean").fit(x_train, y_train)
    baseline_predictions = baseline.predict(x_test)
    metrics = {}
    for prefix, predicted in (("", predictions), ("baseline_", baseline_predictions)):
        metrics.update(
            {
                f"{prefix}mae": float(mean_absolute_error(y_test, predicted)),
                f"{prefix}rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
                f"{prefix}r2": float(r2_score(y_test, predicted)),
            }
        )
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("Training produced nonfinite evaluation metrics.")
    metrics.update(
        train_rows=len(x_train),
        test_rows=len(x_test),
        target_column=target,
        feature_columns=columns,
        random_state=random_state,
        test_size=test_size,
    )

    example = x_train.head(5)
    requirements = [f"mlflow=={mlflow.__version__}"] + [
        f"{package}=={version(package)}"
        for package in (
            "scikit-learn", "pandas", "numpy", "scipy",
            "cloudpickle", "joblib", "threadpoolctl",
        )
    ] + [
        "azureml-inference-server-http==1.6.1",
        "azureml-ai-monitoring==1.0.0",
    ]
    mlflow.sklearn.save_model(
        sk_model=model,
        path=str(model_output),
        signature=infer_signature(x_train, model.predict(x_train)),
        input_example=example,
        pip_requirements=requirements,
    )
    output = Path(metrics_output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    request = {"input_data": json.loads(x_test.head(5).to_json(orient="split"))}
    (output / "sample_request.json").write_text(
        json.dumps(request, indent=2, allow_nan=False), encoding="utf-8"
    )
    return metrics


def _log_remote(metrics: dict, metrics_output: str | Path) -> None:
    if not os.environ.get("AZUREML_RUN_ID"):
        return
    tracking_uri = mlflow.get_tracking_uri()
    if not tracking_uri.startswith("azureml://"):
        raise ValueError("Remote training requires Azure ML's MLFLOW_TRACKING_URI.")
    mlflow.set_tracking_uri(tracking_uri)
    # Azure ML jobs already have a run; do not start or end another run here.
    mlflow.log_metrics(
        {key: metrics[key] for key in (
            "mae", "rmse", "r2", "baseline_mae", "baseline_rmse", "baseline_r2",
            "train_rows", "test_rows",
        )}
    )
    mlflow.log_params(
        {
            "target_column": metrics["target_column"],
            "feature_columns": json.dumps(metrics["feature_columns"]),
            "random_state": metrics["random_state"],
            "test_size": metrics["test_size"],
            "estimator": "LinearRegression",
        }
    )
    mlflow.log_artifacts(str(metrics_output), artifact_path="evaluation")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--features", default="")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--model-output", required=True)
    parser.add_argument("--metrics-output", required=True)
    args = parser.parse_args(argv)
    metrics = train(
        args.data, args.target, args.features, args.test_size, args.random_state,
        args.model_output, args.metrics_output,
    )
    _log_remote(metrics, args.metrics_output)
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
