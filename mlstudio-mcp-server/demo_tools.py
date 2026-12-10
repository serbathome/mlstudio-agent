"""Constrained SDK-backed tools for a CPU regression demonstration."""

import csv
import io
import json
import math
import random
import re
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from azure.ai.ml import Input, Output, command
from azure.ai.ml.entities import (
    AmlCompute,
    AzureBlobDatastore,
    BatchEndpoint,
    Environment,
    ManagedOnlineDeployment,
    ManagedOnlineEndpoint,
    Model,
    ModelBatchDeployment,
    ModelBatchDeploymentSettings,
    Data,
)
from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import BlobClient


MUTATING_TOOLS = (
    "create_demo_dataset",
    "register_data_asset",
    "create_cpu_compute",
    "delete_demo_compute",
    "train_linear_regression",
    "register_model_from_job",
    "create_online_endpoint",
    "deploy_online_model",
    "set_online_endpoint_traffic",
    "invoke_online_endpoint",
    "delete_online_endpoint",
    "create_batch_endpoint",
    "deploy_batch_model",
    "invoke_batch_endpoint",
    "delete_batch_endpoint",
)
READ_TOOLS = (
    "inspect_dataset",
    "get_training_metrics",
    "list_models",
    "get_online_endpoint",
    "get_online_deployment",
    "get_online_deployment_logs",
    "get_batch_endpoint",
    "get_batch_deployment",
    "get_batch_predictions",
)
DEMO_TAG = {"mlstudio_demo": "linear_regression"}
TRAINING_TAG = {"mlstudio_training": "linear_regression_v1"}


def _confirm(confirm: bool) -> None:
    if not confirm:
        raise ValueError("Set confirm=true only after the user approves this operation.")


def _identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,254}", value):
        raise ValueError("Names must contain only letters, digits, underscores, dots or hyphens.")
    return value


def _column(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("Column names must be identifiers, such as house_size or price.")
    return value


def _new(operations, name: str, **kwargs) -> None:
    try:
        operations.get(name, **kwargs)
    except ResourceNotFoundError:
        return
    raise ValueError(f"'{name}' already exists; choose a new name/version to avoid overwriting it.")


def _operation(poller, **names) -> dict[str, object]:
    return {**names, "operation_status": poller.status()}


def _model_info(model) -> dict[str, object]:
    return {
        "name": model.name,
        "version": model.version,
        "id": model.id,
        "type": model.type,
        "description": model.description,
        "tags": model.tags,
    }


class DemoTools:
    def __init__(self, client, credential, subscription_id, resource_group, workspace):
        self.client = client
        self.credential = credential
        self.subscription_id = subscription_id
        self.resource_group = resource_group
        self.workspace = workspace

    def _asset(self, name: str, version: str):
        asset = self.client.data.get(_identifier(name), version=_identifier(version))
        if asset.type != "uri_file":
            raise ValueError("This demo requires a uri_file CSV data asset, not an MLTable or folder.")
        return asset

    def _datastore_path(self, path: str) -> tuple[str, str]:
        short = re.fullmatch(
            r"azureml://datastores/([^/]+)/paths/(.+)", path, flags=re.IGNORECASE,
        )
        if short:
            datastore, blob = short.groups()
            if not blob.lower().endswith(".csv"):
                raise ValueError("The demo supports CSV files only.")
            return datastore, unquote(blob)
        match = re.fullmatch(
            r"azureml://subscriptions/([^/]+)/resourcegroups/([^/]+)/"
            r"workspaces/([^/]+)/datastores/([^/]+)/paths/(.+)",
            path,
            flags=re.IGNORECASE,
        )
        if not match:
            raise ValueError("Use a workspace azureml://.../datastores/.../paths/file.csv URI.")
        subscription, group, workspace, datastore, blob = match.groups()
        if tuple(value.casefold() for value in (subscription, group, workspace)) != tuple(
            str(value).casefold()
            for value in (self.subscription_id, self.resource_group, self.workspace)
        ):
            raise ValueError("The data path must belong to the configured workspace.")
        if not blob.lower().endswith(".csv"):
            raise ValueError("The demo supports CSV files only.")
        return datastore, unquote(blob)

    def _csv_reader(self, asset):
        path = asset.path
        if not isinstance(path, str) or not path:
            raise ValueError("The data asset has no readable storage path.")
        if path.startswith("azureml://"):
            datastore_name, blob_name = self._datastore_path(path)
            store = self.client.datastores.get(datastore_name)
            if not isinstance(store, AzureBlobDatastore):
                raise ValueError("Dataset inspection supports Azure Blob datastores only.")
            blob = BlobClient(
                account_url=f"https://{store.account_name}.blob.{store.endpoint}",
                container_name=store.container_name,
                blob_name=blob_name,
                credential=self.credential,
            )
        else:
            parsed = urlsplit(path)
            if (
                parsed.scheme != "https"
                or parsed.query
                or not re.fullmatch(
                    r"[a-z0-9]+\.blob\.(core\.windows\.net|core\.usgovcloudapi\.net|"
                    r"core\.chinacloudapi\.cn)", parsed.netloc
                )
            ):
                raise ValueError("Inspection requires a workspace datastore URI or keyless Azure Blob URL.")
            blob = BlobClient.from_blob_url(path, credential=self.credential)
        # Keep reads bounded; never download an arbitrary dataset into agent memory.
        with blob:
            size = blob.get_blob_properties().size
            if size > 4 * 1024 * 1024:
                raise ValueError("Demo inspection is limited to CSV files up to 4 MiB.")
            text = blob.download_blob(
                offset=0, length=min(size, 4 * 1024 * 1024), max_concurrency=1,
            ).readall().decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("The CSV must have a nonempty header with unique column names.")
        if len(reader.fieldnames) > 100:
            raise ValueError("The demo supports at most 100 columns.")
        return reader

    def _cpu_cluster(self, name: str):
        compute = self.client.compute.get(_identifier(name))
        if compute.type != "amlcompute" or compute.provisioning_state != "Succeeded":
            raise ValueError("Choose a provisioned Azure ML compute cluster.")
        if compute.size.casefold().startswith("standard_n"):
            raise ValueError("Choose a CPU cluster, not a GPU cluster, for this demo.")
        return compute

    def create_demo_dataset(
        self, name: str = "regression-demo", version: str = "1",
        rows: int = 200, include_target: bool = True, confirm: bool = False,
    ) -> dict[str, object]:
        """Register a reproducible synthetic CSV for regression. No external data or downloads."""
        _confirm(confirm)
        _identifier(name)
        _identifier(version)
        if not 50 <= rows <= 10000:
            raise ValueError("rows must be between 50 and 10000.")
        _new(self.client.data, name, version=version)
        rng = random.Random(42)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "housing.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["size", "bedrooms", "age"] + (["price"] if include_target else []))
                for _ in range(rows):
                    size, bedrooms, age = rng.randint(40, 250), rng.randint(1, 5), rng.randint(0, 80)
                    price = 50000 + 2300 * size + 12000 * bedrooms - 800 * age + rng.gauss(0, 10000)
                    writer.writerow(
                        [float(size), float(bedrooms), float(age)]
                        + ([round(price, 2)] if include_target else [])
                    )
            asset = self.client.data.create_or_update(Data(
                name=name, version=version, type="uri_file", path=str(path),
                description="Synthetic housing regression demo; not real market data.",
                tags=DEMO_TAG,
            ))
        return {
            "name": asset.name, "version": asset.version, "id": asset.id,
            "rows": rows, "target_column": "price" if include_target else None,
            "feature_columns": ["size", "bedrooms", "age"],
            "sample_request": {"input_data": {
                "columns": ["size", "bedrooms", "age"],
                "index": [0], "data": [[100.0, 3.0, 10.0]],
            }},
        }

    def register_data_asset(
        self, name: str, version: str, datastore_path: str,
        description: str = "", confirm: bool = False,
    ) -> dict[str, object]:
        """Register a CSV already uploaded to a datastore in this workspace; no local-file access."""
        _confirm(confirm)
        _identifier(name)
        _identifier(version)
        self._datastore_path(datastore_path)
        _new(self.client.data, name, version=version)
        asset = self.client.data.create_or_update(Data(
            name=name, version=version, type="uri_file", path=datastore_path,
            description=description,
        ))
        return {"name": asset.name, "version": asset.version, "id": asset.id, "path": asset.path}

    def inspect_dataset(
        self, name: str, version: str, target_column: str,
        max_rows: int = 1000, preview_rows: int = 0,
    ) -> dict[str, object]:
        """Inspect a bounded CSV sample; preview_rows explicitly opts into returning raw rows."""
        _column(target_column)
        if not 10 <= max_rows <= 10000 or not 0 <= preview_rows <= 5:
            raise ValueError("max_rows must be 10-10000 and preview_rows must be 0-5.")
        reader = self._csv_reader(self._asset(name, version))
        columns = reader.fieldnames
        if target_column not in columns:
            raise ValueError(f"Target column '{target_column}' is missing.")
        rows = list(islice(reader, max_rows + 1))
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        if not rows:
            raise ValueError("The dataset has no data rows.")
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError("CSV rows must have the same number of fields as the header.")
        summary = {}
        for column in columns:
            values = [row[column] for row in rows if row[column].strip()]
            numeric = True
            for value in values:
                try:
                    number = float(value)
                except ValueError:
                    numeric = False
                    break
                if not math.isfinite(number):
                    numeric = False
                    break
            summary[column] = {
                "type": "numeric" if values and numeric else "categorical",
                "missing": len(rows) - len(values),
            }
        target = summary[target_column]
        return {
            "name": name, "version": version, "sampled_rows": len(rows),
            "truncated": truncated, "columns": summary,
            "target_column": target_column,
            "target_is_valid_numeric_sample": target["type"] == "numeric" and target["missing"] == 0,
            "preview": rows[:preview_rows],
        }

    def create_cpu_compute(
        self, name: str, vm_size: str = "Standard_DS3_v2", confirm: bool = False,
    ) -> dict[str, object]:
        """Create a demo CPU cluster with min=0, max=1. Requires quota and can incur charges."""
        _confirm(confirm)
        _identifier(name)
        # Restrict the demo to known CPU families; never accidentally request a GPU.
        if not re.fullmatch(r"Standard_(DS[2-4]_v2|D[2-4]s_v[3-5])", vm_size, flags=re.IGNORECASE):
            raise ValueError("Use a small CPU size such as Standard_DS3_v2 or Standard_D2s_v5.")
        _new(self.client.compute, name)
        poller = self.client.compute.begin_create_or_update(AmlCompute(
            name=name, size=vm_size, min_instances=0, max_instances=1,
            idle_time_before_scale_down=120, tags=DEMO_TAG,
        ))
        return _operation(poller, name=name)

    def delete_demo_compute(self, name: str, confirm: bool = False) -> dict[str, object]:
        """Delete only a cluster tagged by create_cpu_compute; ensure no jobs still need it."""
        _confirm(confirm)
        compute = self.client.compute.get(name)
        if (compute.tags or {}).get("mlstudio_demo") != "linear_regression":
            raise ValueError("Only compute created and tagged by this demo can be deleted here.")
        return _operation(self.client.compute.begin_delete(name), name=name)

    def train_linear_regression(
        self, data_name: str, data_version: str, target_column: str,
        compute_name: str, feature_columns: list[str] | None = None,
        test_size: float = 0.2, random_state: int = 42, confirm: bool = False,
    ) -> dict[str, object]:
        """Submit fixed sklearn training code on an existing CPU cluster, not arbitrary scripts."""
        _confirm(confirm)
        _column(target_column)
        features = feature_columns or []
        for column in features:
            _column(column)
        if len(features) != len(set(features)) or target_column in features:
            raise ValueError("Features must be unique and must not include the target.")
        if not math.isfinite(test_size) or not 0.1 <= test_size <= 0.4:
            raise ValueError("test_size must be between 0.1 and 0.4.")
        if isinstance(random_state, bool) or not 0 <= random_state <= 2**32 - 1:
            raise ValueError("random_state must be a nonnegative 32-bit integer.")
        asset = self._asset(data_name, data_version)
        self._cpu_cluster(compute_name)
        folder = Path(__file__).with_name("regression")
        job = command(
            display_name="agent-linear-regression",
            experiment_name="agent-regression-demo",
            code=str(folder),
            command=(
                'python train.py --data "${{inputs.training_data}}" '
                '--target "${{inputs.target_column}}" --features "${{inputs.feature_columns}}" '
                '--test-size ${{inputs.test_size}} --random-state ${{inputs.random_state}} '
                '--model-output "${{outputs.model}}" --metrics-output "${{outputs.metrics}}"'
            ),
            inputs={
                "training_data": Input(type="uri_file", path=asset.id, mode="ro_mount"),
                "target_column": target_column, "feature_columns": ",".join(features),
                "test_size": test_size, "random_state": random_state,
            },
            outputs={"model": Output(type="mlflow_model"), "metrics": Output(type="uri_folder")},
            environment=Environment(
                image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest",
                conda_file=str(folder / "conda.yaml"),
            ),
            compute=compute_name, instance_count=1, timeout=3600,
            tags={**DEMO_TAG, **TRAINING_TAG, "data_asset_id": asset.id},
        )
        submitted = self.client.jobs.create_or_update(job)
        return {"name": submitted.name, "id": submitted.id, "status": submitted.status}

    def _completed_training(self, job_name: str):
        job = self.client.jobs.get(_identifier(job_name))
        if (job.tags or {}).get("mlstudio_training") != TRAINING_TAG["mlstudio_training"]:
            raise ValueError("Use a job submitted by train_linear_regression.")
        if job.status != "Completed":
            raise ValueError(f"Training job is not completed (status: {job.status}).")
        return job

    def get_training_metrics(self, job_name: str) -> dict[str, object]:
        """Return held-out metrics, baseline comparison and a feature-only sample inference request."""
        self._completed_training(job_name)
        with TemporaryDirectory() as directory:
            self.client.jobs.download(job_name, download_path=directory, output_name="metrics")
            files = list(Path(directory).rglob("metrics.json"))
            if len(files) != 1:
                raise ValueError("Expected exactly one metrics.json training output.")
            if files[0].stat().st_size > 1024 * 1024:
                raise ValueError("Metrics output is unexpectedly large.")
            metrics = json.loads(files[0].read_text(encoding="utf-8"))
            requests = list(Path(directory).rglob("sample_request.json"))
            if len(requests) != 1:
                raise ValueError("Expected exactly one sample_request.json training output.")
            if requests[0].stat().st_size > 1024 * 1024:
                raise ValueError("Sample request output is unexpectedly large.")
            sample = json.loads(requests[0].read_text(encoding="utf-8"))
        for key in ("mae", "rmse", "r2", "baseline_mae", "baseline_rmse", "baseline_r2"):
            value = metrics.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Missing or nonfinite metric: {key}.")
        return {
            "job_name": job_name, "metrics": metrics,
            "beats_mean_baseline_rmse": metrics["rmse"] < metrics["baseline_rmse"],
            "sample_request": sample,
            "interpretation": "MAE/RMSE are in target units (lower is better); R2 closer to 1 is better.",
        }

    def register_model_from_job(
        self, job_name: str, model_name: str, version: str,
        confirm: bool = False,
    ) -> dict[str, object]:
        """Register the MLflow model output from completed approved training; review quality first."""
        _confirm(confirm)
        job = self._completed_training(job_name)
        _identifier(model_name)
        _identifier(version)
        _new(self.client.models, model_name, version=version)
        model = self.client.models.create_or_update(Model(
            name=model_name, version=version, type="mlflow_model",
            path=f"azureml://jobs/{job_name}/outputs/model/paths/",
            description="Linear regression trained through the approved agent demo.",
            tags={**DEMO_TAG, "training_job": job_name, "data_asset_id": job.tags["data_asset_id"]},
        ))
        return _model_info(model)

    def list_models(self, name: str | None = None, limit: int = 50) -> dict[str, object]:
        """List model metadata; status=not_found explicitly identifies an absent named model."""
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")
        if name is not None:
            _identifier(name)
        try:
            models = [
                _model_info(model) for model in islice(self.client.models.list(name=name), limit)
            ]
        except ResourceNotFoundError as error:
            codes = {getattr(error.error, "code", None)}
            codes.update(
                getattr(detail, "code", None)
                for detail in getattr(error.error, "details", None) or []
            )
            if name is None or "ModelNotFound" not in codes:
                raise
            return {"name": name, "status": "not_found", "models": []}
        return {"name": name, "status": "found" if models else "empty", "models": models}

    def _mlflow_model(self, name: str, version: str) -> str:
        model = self.client.models.get(_identifier(name), version=_identifier(version))
        if model.type != "mlflow_model":
            raise ValueError("No-code deployment requires an MLflow model.")
        return model.id

    def _endpoint(self, operations, name: str):
        try:
            return operations.get(name)
        except ResourceNotFoundError as error:
            if error.status_code != 404 or getattr(error.error, "code", None) != "ResourceNotFound":
                raise
            # ARM uses the same code for missing parent resources.
            self.client.workspaces.get(self.workspace)
            return None

    def create_online_endpoint(self, name: str, confirm: bool = False) -> dict[str, object]:
        """Create an Entra-authenticated online endpoint. Does not deploy a model or allocate traffic."""
        _confirm(confirm)
        _identifier(name)
        _new(self.client.online_endpoints, name)
        poller = self.client.online_endpoints.begin_create_or_update(
            ManagedOnlineEndpoint(name=name, auth_mode="aad_token", tags=DEMO_TAG)
        )
        return _operation(poller, endpoint_name=name)

    def deploy_online_model(
        self, endpoint_name: str, deployment_name: str, model_name: str,
        model_version: str, instance_type: str = "Standard_DS3_v2",
        confirm: bool = False,
    ) -> dict[str, object]:
        """Deploy one MLflow model instance. Incurs ongoing charges; traffic is configured separately."""
        _confirm(confirm)
        _identifier(endpoint_name)
        _identifier(deployment_name)
        _identifier(instance_type)
        _new(self.client.online_deployments, deployment_name, endpoint_name=endpoint_name)
        poller = self.client.online_deployments.begin_create_or_update(ManagedOnlineDeployment(
            name=deployment_name, endpoint_name=endpoint_name,
            model=self._mlflow_model(model_name, model_version),
            instance_type=instance_type, instance_count=1, tags=DEMO_TAG,
        ))
        return _operation(poller, endpoint_name=endpoint_name, deployment_name=deployment_name)

    def get_online_endpoint(self, name: str) -> dict[str, object]:
        """Get state, URI and traffic; status=not_found confirms absence, including after deletion."""
        endpoint = self._endpoint(self.client.online_endpoints, name)
        if endpoint is None:
            return {"name": name, "status": "not_found"}
        return {
            "name": endpoint.name, "status": "found", "provisioning_state": endpoint.provisioning_state,
            "scoring_uri": endpoint.scoring_uri, "auth_mode": endpoint.auth_mode,
            "traffic": endpoint.traffic,
        }

    def get_online_deployment(self, endpoint_name: str, deployment_name: str) -> dict[str, object]:
        """Poll online deployment readiness before routing traffic or invoking."""
        deployment = self.client.online_deployments.get(deployment_name, endpoint_name=endpoint_name)
        return {
            "name": deployment.name, "endpoint_name": endpoint_name,
            "provisioning_state": deployment.provisioning_state,
            "model": deployment.model, "instance_type": deployment.instance_type,
            "instance_count": deployment.instance_count,
        }

    def get_online_deployment_logs(
        self, endpoint_name: str, deployment_name: str, lines: int = 100,
    ) -> dict[str, str]:
        """Get bounded inference-container logs for a failed or starting deployment."""
        if not 1 <= lines <= 1000:
            raise ValueError("lines must be between 1 and 1000.")
        logs = self.client.online_deployments.get_logs(
            deployment_name, endpoint_name, lines=lines,
        )
        return {"logs": logs[-20000:]}

    def set_online_endpoint_traffic(
        self, endpoint_name: str, deployment_name: str, confirm: bool = False,
    ) -> dict[str, object]:
        """Route 100% of endpoint traffic to a ready deployment; replaces any existing traffic split."""
        _confirm(confirm)
        deployment = self.client.online_deployments.get(deployment_name, endpoint_name=endpoint_name)
        if deployment.provisioning_state != "Succeeded":
            raise ValueError("Deployment must be Succeeded before assigning traffic.")
        endpoint = self.client.online_endpoints.get(endpoint_name)
        endpoint.traffic = {deployment_name: 100}
        return _operation(
            self.client.online_endpoints.begin_create_or_update(endpoint),
            endpoint_name=endpoint_name,
        )

    def invoke_online_endpoint(
        self, endpoint_name: str, columns: list[str],
        rows: list[list[str | int | float | None]],
        deployment_name: str | None = None, confirm: bool = False,
    ) -> dict[str, object]:
        """Score up to 100 feature-only rows using Entra identity; no keys returned."""
        _confirm(confirm)
        if (
            not 1 <= len(columns) <= 100 or len(columns) != len(set(columns))
            or not 1 <= len(rows) <= 100 or any(len(row) != len(columns) for row in rows)
        ):
            raise ValueError("Supply 1-100 unique columns and 1-100 equally sized rows.")
        request = {"input_data": {"columns": columns, "index": list(range(len(rows))), "data": rows}}
        text = json.dumps(request, allow_nan=False)
        if len(text.encode("utf-8")) > 1024 * 1024:
            raise ValueError("Inference request must be at most 1 MiB.")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "request.json"
            path.write_text(text, encoding="utf-8")
            result = self.client.online_endpoints.invoke(
                endpoint_name, request_file=str(path), deployment_name=deployment_name,
            )
        return {"endpoint_name": endpoint_name, "predictions": json.loads(result)}

    def delete_online_endpoint(self, name: str, confirm: bool = False) -> dict[str, object]:
        """Delete an online endpoint AND all its deployments, stopping serving after deletion completes."""
        _confirm(confirm)
        return _operation(self.client.online_endpoints.begin_delete(name=name), endpoint_name=name)

    def create_batch_endpoint(self, name: str, confirm: bool = False) -> dict[str, object]:
        """Create an Entra-authenticated batch scoring endpoint."""
        _confirm(confirm)
        _identifier(name)
        _new(self.client.batch_endpoints, name)
        return _operation(
            self.client.batch_endpoints.begin_create_or_update(BatchEndpoint(name=name, tags=DEMO_TAG)),
            endpoint_name=name,
        )

    def deploy_batch_model(
        self, endpoint_name: str, deployment_name: str, model_name: str,
        model_version: str, compute_name: str, confirm: bool = False,
    ) -> dict[str, object]:
        """Create an MLflow batch deployment on an existing CPU cluster; invoke with its explicit name."""
        _confirm(confirm)
        for value in (endpoint_name, deployment_name, compute_name):
            _identifier(value)
        self._cpu_cluster(compute_name)
        _new(self.client.batch_deployments, deployment_name, endpoint_name=endpoint_name)
        deployment = ModelBatchDeployment(
            name=deployment_name, endpoint_name=endpoint_name,
            model=self._mlflow_model(model_name, model_version), compute=compute_name,
            settings=ModelBatchDeploymentSettings(
                mini_batch_size=1, instance_count=1, max_concurrency_per_instance=1,
                output_action="append_row", output_file_name="predictions.csv", error_threshold=0,
            ),
            tags=DEMO_TAG,
        )
        return _operation(
            self.client.batch_deployments.begin_create_or_update(deployment),
            endpoint_name=endpoint_name, deployment_name=deployment_name,
        )

    def get_batch_endpoint(self, name: str) -> dict[str, object]:
        """Poll batch endpoint state; status=not_found confirms absence, including after deletion."""
        endpoint = self._endpoint(self.client.batch_endpoints, name)
        if endpoint is None:
            return {"name": name, "status": "not_found"}
        return {
            "name": endpoint.name, "status": "found", "provisioning_state": endpoint.provisioning_state,
            "scoring_uri": endpoint.scoring_uri, "default_deployment_name": endpoint.default_deployment_name,
        }

    def get_batch_deployment(self, endpoint_name: str, deployment_name: str) -> dict[str, object]:
        """Poll batch deployment readiness."""
        deployment = self.client.batch_deployments.get(deployment_name, endpoint_name=endpoint_name)
        return {
            "name": deployment.name, "provisioning_state": deployment.provisioning_state,
            "compute": deployment.compute, "model": deployment.model,
        }

    def invoke_batch_endpoint(
        self, endpoint_name: str, deployment_name: str,
        data_name: str, data_version: str, confirm: bool = False,
    ) -> dict[str, object]:
        """Submit scoring for a CSV asset with training feature columns; incurs compute charges."""
        _confirm(confirm)
        asset = self._asset(data_name, data_version)
        job = self.client.batch_endpoints.invoke(
            endpoint_name=endpoint_name, deployment_name=deployment_name,
            inputs={"input": Input(type="uri_file", path=asset.id)},
        )
        return {"name": job.name, "id": job.id, "status": job.status}

    def get_batch_predictions(
        self, job_name: str, max_rows: int = 20,
    ) -> dict[str, object]:
        """Preview batch predictions after completion; full output remains available via download_job_outputs."""
        if not 1 <= max_rows <= 100:
            raise ValueError("max_rows must be between 1 and 100.")
        job = self.client.jobs.get(job_name)
        if job.status != "Completed":
            raise ValueError(f"Batch scoring is not completed (status: {job.status}).")
        with TemporaryDirectory() as directory:
            self.client.jobs.download(job_name, download_path=directory, output_name="score")
            files = list(Path(directory).rglob("predictions.csv"))
            if len(files) != 1:
                raise ValueError("Expected exactly one predictions.csv in the batch score output.")
            with files[0].open(encoding="utf-8-sig", newline="") as file:
                rows = list(islice(csv.reader(file), max_rows + 1))
        return {
            "job_name": job_name, "output_name": "score",
            "rows": rows[:max_rows], "truncated": len(rows) > max_rows,
        }

    def delete_batch_endpoint(self, name: str, confirm: bool = False) -> dict[str, object]:
        """Delete a batch endpoint and its deployments; already submitted scoring jobs are separate."""
        _confirm(confirm)
        return _operation(self.client.batch_endpoints.begin_delete(name=name), endpoint_name=name)
