import csv
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from azure.ai.ml.entities import AzureBlobDatastore, AzureFileDatastore, BatchEndpoint, ManagedOnlineEndpoint, Model
from azure.ai.ml._utils.utils import validate_ml_flow_folder
from azure.core.exceptions import HttpResponseError, ResourceNotFoundError
from azure.storage.blob import BlobClient
import yaml

from demo_tools import DemoTools, MUTATING_TOOLS, TRAINING_TAG


class DemoToolTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.tools = DemoTools(self.client, Mock(), "sub", "rg", "ws")
        for collection in (
            "data", "models", "compute", "online_endpoints", "online_deployments",
            "batch_endpoints", "batch_deployments",
        ):
            getattr(self.client, collection).get.side_effect = ResourceNotFoundError("missing")

    def asset(self):
        asset = SimpleNamespace(
            name="data", version="1", id="azureml:data:1", type="uri_file",
            path="azureml://subscriptions/sub/resourcegroups/rg/workspaces/ws/"
                 "datastores/workspaceblobstore/paths/data.csv",
        )
        self.client.data.get.side_effect = None
        self.client.data.get.return_value = asset
        return asset

    def compute(self):
        self.client.compute.get.side_effect = None
        self.client.compute.get.return_value = SimpleNamespace(
            type="amlcompute", provisioning_state="Succeeded", size="Standard_DS3_v2",
        )

    def training(self, status="Completed"):
        self.client.jobs.get.return_value = SimpleNamespace(
            status=status, tags={**TRAINING_TAG, "data_asset_id": "azureml:data:1"},
        )

    def model(self):
        self.client.models.get.side_effect = None
        self.client.models.get.return_value = SimpleNamespace(
            type="mlflow_model", id="azureml:regression:1",
        )

    def test_every_mutation_checks_confirmation_before_using_client(self):
        import inspect

        for name in MUTATING_TOOLS:
            with self.subTest(tool=name):
                method = getattr(self.tools, name)
                arguments = {
                    key: "test" for key, parameter in inspect.signature(method).parameters.items()
                    if parameter.default is inspect.Parameter.empty
                }
                with self.assertRaisesRegex(ValueError, "confirm=true"):
                    method(**arguments)
        self.assertEqual(self.client.mock_calls, [])

    def test_demo_dataset_upload_is_deterministic_and_scoring_excludes_target(self):
        uploaded = []

        def upload(asset):
            uploaded.append(Path(asset.path).read_text(encoding="utf-8"))
            return SimpleNamespace(name=asset.name, version=asset.version, id="asset-id")

        self.client.data.create_or_update.side_effect = upload
        first = self.tools.create_demo_dataset(confirm=True)
        self.tools.create_demo_dataset(confirm=True)
        scoring = self.tools.create_demo_dataset(include_target=False, confirm=True)
        self.assertEqual(uploaded[0], uploaded[1])
        self.assertEqual(len(list(csv.DictReader(io.StringIO(uploaded[0])))), 200)
        self.assertEqual(uploaded[2].splitlines()[0], "size,bedrooms,age")
        self.assertEqual(first["target_column"], "price")
        self.assertIsNone(scoring["target_column"])
        self.assertEqual(first["sample_request"]["input_data"]["columns"], ["size", "bedrooms", "age"])

    def test_registration_rejects_cross_workspace_and_local_paths(self):
        for path in (
            r"C:\secret.csv", "https://example.com/data.csv",
            "azureml://subscriptions/sub/resourcegroups/rg/workspaces/other/"
            "datastores/store/paths/data.csv",
        ):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    self.tools.register_data_asset("data", "1", path, confirm=True)
        self.client.data.create_or_update.assert_not_called()

    def test_existing_assets_are_not_overwritten(self):
        self.asset()
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.tools.create_demo_dataset(confirm=True)
        self.client.data.create_or_update.assert_not_called()

    def test_inspection_is_bounded_and_does_not_preview_by_default(self):
        asset = self.asset()
        self.client.datastores.get.return_value = AzureBlobDatastore(
            name="workspaceblobstore", account_name="storage", container_name="data",
        )
        text = "x,price\n" + "".join(f"{i},{i * 2}\n" for i in range(20))
        with patch("demo_tools.BlobClient") as blob:
            instance = blob.return_value
            instance.get_blob_properties.return_value.size = len(text)
            instance.download_blob.return_value.readall.return_value = text.encode()
            result = self.tools.inspect_dataset("data", "1", "price", max_rows=10)
            self.assertTrue(result["truncated"])
            self.assertTrue(result["target_is_valid_numeric_sample"])
            self.assertEqual(result["preview"], [])
            asset.path = "azureml://datastores/workspaceblobstore/paths/data.csv"
            self.tools.inspect_dataset("data", "1", "price", max_rows=10)
            self.client.datastores.get.assert_called_with("workspaceblobstore")
            instance.get_blob_properties.return_value.size = 5 * 1024 * 1024
            with self.assertRaisesRegex(ValueError, "4 MiB"):
                self.tools.inspect_dataset("data", "1", "price")
            self.assertEqual(instance.download_blob.call_count, 2)

    def test_inspection_rejects_non_blob_datastores_before_storage_access(self):
        self.asset()
        self.client.datastores.get.return_value = AzureFileDatastore(
            name="files", account_name="storage", file_share_name="data",
        )
        with patch("demo_tools.BlobClient") as blob:
            with self.assertRaisesRegex(ValueError, "Azure Blob datastores only"):
                self.tools.inspect_dataset("data", "1", "price")
        blob.assert_not_called()

    def test_inspection_uses_valid_bounded_download_arguments_with_real_blob_sdk(self):
        self.asset()
        self.client.datastores.get.return_value = AzureBlobDatastore(
            name="workspaceblobstore", account_name="storage", container_name="data",
        )
        text = b"size,price\n100.0,250000.0\n"
        with patch.object(
            BlobClient, "get_blob_properties", return_value=SimpleNamespace(size=len(text)),
        ), patch("azure.storage.blob._blob_client.StorageStreamDownloader") as download:
            download.return_value.readall.return_value = text
            result = self.tools.inspect_dataset("data", "1", "price")
        self.assertEqual(result["sampled_rows"], 1)
        self.assertTrue(result["target_is_valid_numeric_sample"])
        self.assertEqual(download.call_args.kwargs["start_range"], 0)
        self.assertEqual(download.call_args.kwargs["end_range"], len(text) - 1)

    def test_training_builds_fixed_job_and_rejects_command_injection(self):
        self.asset()
        self.compute()
        self.client.jobs.create_or_update.return_value = SimpleNamespace(name="run", id="id", status="Preparing")
        result = self.tools.train_linear_regression(
            "data", "1", "price", "cpu", ["size", "age"], confirm=True,
        )
        job = self.client.jobs.create_or_update.call_args.args[0]
        with io.StringIO() as stream:
            job.dump(stream)
            definition = yaml.safe_load(stream.getvalue())
        self.assertEqual(definition["inputs"]["training_data"]["path"], "azureml:data:1")
        self.assertEqual(definition["inputs"]["feature_columns"], "size,age")
        self.assertEqual(definition["outputs"]["model"]["type"], "mlflow_model")
        self.assertEqual(job.tags["mlstudio_training"], TRAINING_TAG["mlstudio_training"])
        self.assertIn("python train.py", job.command)
        self.assertEqual(result["name"], "run")
        for target, features in (('price"; echo hacked', []), ("price", ["price"]), ("price", ["x", "x"])):
            with self.subTest(target=target, features=features):
                with self.assertRaises(ValueError):
                    self.tools.train_linear_regression("data", "1", target, "cpu", features, confirm=True)
        self.assertEqual(self.client.jobs.create_or_update.call_count, 1)

    def test_training_requires_provisioned_cluster_and_valid_split(self):
        self.asset()
        self.compute()
        self.client.compute.get.return_value.provisioning_state = "Creating"
        with self.assertRaisesRegex(ValueError, "provisioned"):
            self.tools.train_linear_regression("data", "1", "price", "cpu", confirm=True)
        self.client.compute.get.return_value.provisioning_state = "Succeeded"
        self.client.compute.get.return_value.size = "Standard_NC6s_v3"
        with self.assertRaisesRegex(ValueError, "CPU cluster"):
            self.tools.train_linear_regression("data", "1", "price", "cpu", confirm=True)
        for split in (0, 0.9, float("nan")):
            with self.assertRaises(ValueError):
                self.tools.train_linear_regression("data", "1", "price", "cpu", test_size=split, confirm=True)
        self.client.jobs.create_or_update.assert_not_called()

    def test_metrics_read_named_output_and_report_real_baseline(self):
        self.training()
        metrics = {
            "mae": 1.0, "rmse": 2.0, "r2": 0.9, "baseline_mae": 4.0,
            "baseline_rmse": 5.0, "baseline_r2": -0.1,
        }

        def download(name, *, download_path, output_name):
            self.assertEqual(output_name, "metrics")
            Path(download_path, "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            Path(download_path, "sample_request.json").write_text('{"input_data": {}}', encoding="utf-8")

        self.client.jobs.download.side_effect = download
        result = self.tools.get_training_metrics("run")
        self.assertTrue(result["beats_mean_baseline_rmse"])
        self.assertEqual(result["metrics"]["r2"], 0.9)
        metrics["rmse"] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.tools.get_training_metrics("run")

    def test_model_registration_requires_completed_approved_training_and_tracks_provenance(self):
        self.training("Running")
        with self.assertRaisesRegex(ValueError, "not completed"):
            self.tools.register_model_from_job("run", "model", "1", confirm=True)
        self.training()
        self.tools.register_model_from_job("run", "model", "1", confirm=True)
        model = self.client.models.create_or_update.call_args.args[0]
        self.assertEqual(model.path, "azureml://jobs/run/outputs/model/paths/")
        validate_ml_flow_folder(model.path, model.type)
        self.assertEqual(model.type, "mlflow_model")
        self.assertEqual(model.tags["training_job"], "run")
        self.assertEqual(model.tags["data_asset_id"], "azureml:data:1")
        self.client.jobs.get.return_value.tags = {}
        with self.assertRaisesRegex(ValueError, "train_linear_regression"):
            self.tools.get_training_metrics("run")

    def test_model_listing_reports_absent_container_from_lazy_sdk_iterator(self):
        error = ResourceNotFoundError("Model container not found")
        error.error = SimpleNamespace(
            code="UserError", details=[SimpleNamespace(code="ModelNotFound")],
        )

        def versions():
            raise error
            yield

        self.client.models.list.return_value = versions()
        self.assertEqual(
            self.tools.list_models("new-model"),
            {"name": "new-model", "status": "not_found", "models": []},
        )

    def test_model_listing_preserves_other_service_errors(self):
        for error in (
            ResourceNotFoundError("Workspace not found"),
            HttpResponseError("Permission denied"),
        ):
            with self.subTest(error=type(error).__name__):
                self.client.models.list.side_effect = error
                with self.assertRaises(type(error)):
                    self.tools.list_models("model")
        self.client.models.list.side_effect = None
        missing = ResourceNotFoundError("Workspace not found")
        missing.error = SimpleNamespace(code="ModelNotFound", details=[])
        self.client.models.list.side_effect = missing
        with self.assertRaises(ResourceNotFoundError):
            self.tools.list_models()

    def test_model_listing_serializes_real_sdk_entities_and_empty_results(self):
        self.client.models.list.return_value = [
            Model(name="regression", version="1", type="mlflow_model", description="Demo"),
        ]
        result = self.tools.list_models("regression", limit=1)
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["models"][0]["version"], "1")
        self.assertEqual(result["models"][0]["type"], "mlflow_model")
        json.dumps(result)
        self.client.models.list.return_value = []
        self.assertEqual(
            self.tools.list_models(),
            {"name": None, "status": "empty", "models": []},
        )

    def test_online_creation_is_aad_and_deployment_does_not_silently_change_traffic(self):
        self.client.online_endpoints.begin_create_or_update.return_value.status.return_value = "InProgress"
        result = self.tools.create_online_endpoint("demo", confirm=True)
        endpoint = self.client.online_endpoints.begin_create_or_update.call_args.args[0]
        self.assertIsInstance(endpoint, ManagedOnlineEndpoint)
        self.assertEqual(endpoint.auth_mode, "aad_token")
        self.assertEqual(result["operation_status"], "InProgress")
        self.model()
        self.tools.deploy_online_model("demo", "blue", "model", "1", confirm=True)
        deployment = self.client.online_deployments.begin_create_or_update.call_args.args[0]
        self.assertEqual(deployment.model, "azureml:regression:1")
        self.assertEqual(deployment.instance_count, 1)
        self.assertIsNone(deployment.environment)
        self.assertEqual(self.client.online_endpoints.begin_create_or_update.call_count, 1)

    def test_endpoint_lookup_reports_absence_after_checking_workspace(self):
        for kind in ("online", "batch"):
            with self.subTest(kind=kind):
                operations = getattr(self.client, f"{kind}_endpoints")
                missing = ResourceNotFoundError("Endpoint not found")
                missing.status_code = 404
                missing.error = SimpleNamespace(code="ResourceNotFound")
                operations.get.side_effect = missing
                self.client.workspaces.get.reset_mock()
                self.assertEqual(
                    getattr(self.tools, f"get_{kind}_endpoint")("demo"),
                    {"name": "demo", "status": "not_found"},
                )
                self.client.workspaces.get.assert_called_once_with("ws")
                operations.begin_delete.assert_not_called()
                operations.begin_create_or_update.assert_not_called()

    def test_endpoint_lookup_preserves_existing_endpoint_state(self):
        for kind in ("online", "batch"):
            with self.subTest(kind=kind):
                operations = getattr(self.client, f"{kind}_endpoints")
                operations.get.side_effect = None
                operations.get.return_value = SimpleNamespace(
                    name="demo", provisioning_state="Deleting",
                    scoring_uri="https://example.test/score", auth_mode="aad_token",
                    traffic={"blue": 100}, default_deployment_name="blue",
                )
                result = getattr(self.tools, f"get_{kind}_endpoint")("demo")
                self.assertEqual(result["status"], "found")
                self.assertEqual(result["provisioning_state"], "Deleting")
                self.assertEqual(result["scoring_uri"], "https://example.test/score")
                if kind == "online":
                    self.assertEqual(result["traffic"], {"blue": 100})
                    self.assertEqual(result["auth_mode"], "aad_token")
                else:
                    self.assertEqual(result["default_deployment_name"], "blue")
        self.client.workspaces.get.assert_not_called()

    def test_endpoint_lookup_preserves_permission_parent_and_unrecognized_errors(self):
        missing = ResourceNotFoundError("Endpoint not found")
        missing.status_code = 404
        missing.error = SimpleNamespace(code="ResourceNotFound")
        for kind in ("online", "batch"):
            lookup = getattr(self.tools, f"get_{kind}_endpoint")
            operations = getattr(self.client, f"{kind}_endpoints")
            for error in (
                ResourceNotFoundError("Unrecognized missing resource"),
                HttpResponseError("Permission denied"),
            ):
                with self.subTest(kind=kind, source="endpoint", error=type(error).__name__):
                    operations.get.side_effect = error
                    self.client.workspaces.get.reset_mock()
                    with self.assertRaises(type(error)) as raised:
                        lookup("demo")
                    self.assertIs(raised.exception, error)
                    self.client.workspaces.get.assert_not_called()
            operations.get.side_effect = missing
            for error in (
                ResourceNotFoundError("Workspace not found"),
                HttpResponseError("Workspace access denied"),
            ):
                with self.subTest(kind=kind, source="workspace", error=type(error).__name__):
                    self.client.workspaces.get.side_effect = error
                    with self.assertRaises(type(error)) as raised:
                        lookup("demo")
                    self.assertIs(raised.exception, error)

    def test_traffic_requires_readiness(self):
        self.client.online_deployments.get.side_effect = None
        deployment = self.client.online_deployments.get.return_value
        deployment.provisioning_state = "Creating"
        with self.assertRaisesRegex(ValueError, "Succeeded"):
            self.tools.set_online_endpoint_traffic("demo", "blue", confirm=True)
        deployment.provisioning_state = "Succeeded"
        self.client.online_endpoints.get.side_effect = None
        self.client.online_endpoints.get.return_value = ManagedOnlineEndpoint(name="demo")
        self.tools.set_online_endpoint_traffic("demo", "blue", confirm=True)
        self.assertEqual(
            self.client.online_endpoints.begin_create_or_update.call_args.args[0].traffic,
            {"blue": 100},
        )

    def test_online_invocation_uses_mlflow_shape_and_removes_request_file(self):
        paths = []

        def invoke(name, *, request_file, deployment_name):
            paths.append(Path(request_file))
            payload = json.loads(paths[-1].read_text())
            self.assertEqual(payload, {"input_data": {
                "columns": ["size", "age"], "index": [0], "data": [[100, 10]],
            }})
            return "[250000.0]"

        self.client.online_endpoints.invoke.side_effect = invoke
        result = self.tools.invoke_online_endpoint("demo", ["size", "age"], [[100, 10]], confirm=True)
        self.assertEqual(result["predictions"], [250000.0])
        self.assertFalse(paths[0].exists())
        with self.assertRaises(ValueError):
            self.tools.invoke_online_endpoint("demo", ["size"], [[1, 2]], confirm=True)
        self.assertEqual(self.client.online_endpoints.invoke.call_count, 1)

    def test_batch_uses_mlflow_deployment_and_explicit_deployment_for_invocation(self):
        self.model()
        self.compute()
        self.asset()
        self.tools.create_batch_endpoint("batch", confirm=True)
        endpoint = self.client.batch_endpoints.begin_create_or_update.call_args.args[0]
        self.assertIsInstance(endpoint, BatchEndpoint)
        self.tools.deploy_batch_model("batch", "blue", "model", "1", "cpu", confirm=True)
        deployment = self.client.batch_deployments.begin_create_or_update.call_args.args[0]
        self.assertEqual(deployment.settings.output_file_name, "predictions.csv")
        self.assertEqual(deployment.settings.error_threshold, 0)
        self.assertEqual(deployment.compute, "cpu")
        with io.StringIO() as stream:
            deployment.dump(stream)
            definition = yaml.safe_load(stream.getvalue())
        self.assertEqual(definition["resources"]["instance_count"], 1)
        self.assertEqual(definition["settings"]["output_file_name"], "predictions.csv")
        self.tools.invoke_batch_endpoint("batch", "blue", "data", "1", confirm=True)
        kwargs = self.client.batch_endpoints.invoke.call_args.kwargs
        self.assertEqual(kwargs["deployment_name"], "blue")
        self.assertEqual(kwargs["inputs"]["input"].type, "uri_file")

    def test_batch_predictions_read_score_output_and_limit_preview(self):
        self.client.jobs.get.return_value.status = "Running"
        with self.assertRaisesRegex(ValueError, "not completed"):
            self.tools.get_batch_predictions("batch-job")
        self.client.jobs.get.return_value.status = "Completed"

        def download(name, *, download_path, output_name):
            self.assertEqual(output_name, "score")
            Path(download_path, "predictions.csv").write_text("1.2\n2.3\n3.4\n", encoding="utf-8")

        self.client.jobs.download.side_effect = download
        result = self.tools.get_batch_predictions("batch-job", max_rows=2)
        self.assertEqual(result["rows"], [["1.2"], ["2.3"]])
        self.assertTrue(result["truncated"])

    def test_compute_is_small_autoscaling_cpu_and_delete_rejects_non_demo_resources(self):
        self.tools.create_cpu_compute("cpu", confirm=True)
        compute = self.client.compute.begin_create_or_update.call_args.args[0]
        self.assertEqual((compute.min_instances, compute.max_instances), (0, 1))
        self.assertEqual(compute.idle_time_before_scale_down, 120)
        with self.assertRaises(ValueError):
            self.tools.create_cpu_compute("gpu", vm_size="Standard_NC6s_v3", confirm=True)
        self.client.compute.get.side_effect = None
        self.client.compute.get.return_value.tags = {}
        with self.assertRaisesRegex(ValueError, "Only compute"):
            self.tools.delete_demo_compute("existing", confirm=True)
        self.client.compute.begin_delete.assert_not_called()

    def test_endpoint_cleanup_calls_sdk_delete_without_waiting(self):
        self.client.online_endpoints.begin_delete.return_value.status.return_value = "InProgress"
        self.assertEqual(
            self.tools.delete_online_endpoint("demo", confirm=True)["operation_status"], "InProgress",
        )
        self.tools.delete_batch_endpoint("batch", confirm=True)
        self.client.online_endpoints.begin_delete.assert_called_once_with(name="demo")
        self.client.batch_endpoints.begin_delete.assert_called_once_with(name="batch")


if __name__ == "__main__":
    unittest.main()
