import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from azure.ai.ml import Input, Output
from azure.ai.ml.entities import CommandComponent, PipelineJob
import yaml

import main


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(patch.object(main, "ml_client"))

    def test_pipeline_overrides_preserve_data_contract(self):
        job = main._load_pipeline(
            "split_people", {"dataset": "azureml:other:2", "fraction": 0.25}
        )
        self.assertIsNone(job.name)
        with main.StringIO() as stream:
            job.dump(stream)
            inputs = yaml.safe_load(stream.getvalue())["inputs"]
        self.assertEqual(inputs["fraction"], 0.25)
        self.assertEqual(
            inputs["dataset"],
            {"path": "azureml:other:2", "type": "mltable", "mode": "ro_mount"},
        )

    def test_invalid_template_and_inputs_fail_before_sdk_calls(self):
        for template, inputs in (
            ("../job.yaml", None),
            ("split_people", {"unknown": 1}),
            ("split_people", {"fraction": "0.5"}),
            ("split_people", {"fraction": True}),
            ("split_people", {"dataset": 1}),
        ):
            with self.subTest(template=template, inputs=inputs):
                with self.assertRaises(ValueError):
                    main.submit_pipeline(template, inputs, confirm=True)
        self.client.jobs.create_or_update.assert_not_called()

    def test_mutations_require_confirmation(self):
        with self.assertRaisesRegex(ValueError, "confirm=true"):
            main.submit_pipeline("split_people")
        with self.assertRaisesRegex(ValueError, "confirm=true"):
            main.cancel_job("running-job")
        self.client.jobs.create_or_update.assert_not_called()
        self.client.jobs.begin_cancel.assert_not_called()

    def test_submission_uses_template_and_returns_new_job(self):
        self.client.jobs.create_or_update.return_value = PipelineJob(
            name="new-job", status="Preparing", experiment_name="demo"
        )
        result = main.submit_pipeline(
            "split_people", {"fraction": 0.75}, confirm=True
        )
        submitted = self.client.jobs.create_or_update.call_args.args[0]
        self.assertIsNone(submitted.name)
        self.assertEqual(result["name"], "new-job")
        self.assertEqual(result["status"], "Preparing")

    def test_validation_reports_errors_without_submitting(self):
        self.client.jobs.validate.return_value.passed = False
        self.client.jobs.validate.return_value.error_messages = {"compute": "Not found"}
        result = main.validate_pipeline("split_people")
        self.assertEqual(result, {"passed": False, "errors": {"compute": "Not found"}})
        self.client.jobs.create_or_update.assert_not_called()

    def test_job_listing_limits_iteration_and_filters_children(self):
        def jobs():
            yield PipelineJob(name="child")
            raise AssertionError("Should not consume jobs beyond the limit")

        self.client.jobs.list.return_value = jobs()
        result = main.list_jobs(parent_job_name="parent", limit=1)
        self.assertEqual([job["name"] for job in result], ["child"])
        self.client.jobs.list.assert_called_once_with(parent_job_name="parent")
        with self.assertRaises(ValueError):
            main.list_jobs(limit=0)

    def test_component_contract_includes_input_constraints(self):
        self.client.components.get.return_value = CommandComponent(
            name="split",
            version="1",
            command="echo test",
            environment="azureml:env:1",
            inputs={"fraction": Input(type="number", default=0.5, min=0, max=1)},
            outputs={"result": Output(type="mltable")},
        )
        result = main.get_component("split", "1")
        self.assertEqual(result["inputs"]["fraction"]["min"], 0)
        self.assertEqual(result["inputs"]["fraction"]["max"], 1)
        self.assertEqual(result["outputs"]["result"]["type"], "mltable")
        self.client.components.get.assert_called_once_with("split", version="1")

    def test_job_definition_is_serializable_yaml(self):
        self.client.jobs.get.return_value = PipelineJob(
            name="existing", status="Completed", inputs={"fraction": 0.5}
        )
        result = main.get_job("existing")
        self.assertEqual(result["status"], "Completed")
        self.assertEqual(yaml.safe_load(result["definition"])["inputs"]["fraction"], 0.5)

    def test_logs_are_bounded_and_temporary_files_are_removed(self):
        directories = []

        def download(name, *, download_path):
            directory = Path(download_path)
            directories.append(directory)
            (directory / "driver.log").write_text("one\ntwo\nthree\n", encoding="utf-8")
            (directory / "data.csv").write_text("not a log", encoding="utf-8")

        self.client.jobs.download.side_effect = download
        result = main.get_job_logs("finished", max_lines=2)
        self.assertEqual(result, {"driver.log": "two\nthree\n"})
        self.assertFalse(directories[0].exists())

    def test_missing_logs_and_outputs_raise_errors(self):
        with self.assertRaises(FileNotFoundError):
            main.get_job_logs("finished")
        with TemporaryDirectory() as directory:
            with patch.object(main, "__file__", str(Path(directory) / "main.py")):
                with self.assertRaises(FileNotFoundError):
                    main.download_job_outputs("finished", "missing")

    def test_output_downloads_use_distinct_folders(self):
        def download(name, *, download_path, output_name):
            download_path.mkdir(parents=True)
            (download_path / "output.txt").write_text(output_name, encoding="utf-8")

        self.client.jobs.download.side_effect = download
        with TemporaryDirectory() as directory:
            with patch.object(main, "__file__", str(Path(directory) / "main.py")):
                first = main.download_job_outputs("finished", "result")
                second = main.download_job_outputs("finished", "result")
                self.assertNotEqual(first["directory"], second["directory"])
                self.assertEqual(first["file_count"], 1)
                self.assertEqual(first["files"], ["output.txt"])

    def test_cancellation_reports_operation_status(self):
        self.client.jobs.begin_cancel.return_value.status.return_value = "InProgress"
        self.assertEqual(
            main.cancel_job("running", confirm=True),
            {"name": "running", "operation_status": "InProgress"},
        )
        self.client.jobs.begin_cancel.assert_called_once_with("running")


if __name__ == "__main__":
    unittest.main()
