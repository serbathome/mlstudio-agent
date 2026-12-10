# Azure ML MCP server

## Tools

All tools use the workspace configured by the existing environment variables.
SDK and validation errors propagate to the caller.

| Tools | Purpose |
| --- | --- |
| `get_workspace`, `list_compute` | Workspace and available compute |
| `list_components`, `get_component` | Workspace component versions and input/output contracts |
| `list_data_assets`, `get_data_asset` | Data asset metadata, not dataset contents |
| `list_pipeline_templates` | Approved local templates and their default inputs |
| `validate_pipeline` | SDK server-side validation; may create anonymous assets |
| `submit_pipeline` | Submit a template as a new run; requires `confirm=true` |
| `list_jobs`, `list_pipelines` | Runs, with child-step filtering on `list_jobs` |
| `get_job` | Status and the SDK-visible YAML definition |
| `get_job_logs` | Download finished-job logs and return text tails |
| `download_job_outputs` | Download one named output to a unique folder under `downloads` |
| `cancel_job` | Request cancellation; requires `confirm=true` |

Component, data asset, and job lists accept `limit` (1-100, default 50).
Component/data lists accept an optional `name` to list versions. Getters require
an explicit version. These tools list workspace assets, not registry assets.
Job tools accept job names, not display names. For pipeline steps, call
`list_jobs(parent_job_name="...")`.

The template catalog is the `pipeline_templates` dictionary in `main.py`.
It currently exposes `job.yaml` as `split_people`. Submission does not accept
arbitrary YAML or Python. Input overrides retain the template's data input type
and mode; pass an asset path as a string and parameters as their original types:

```json
{
  "template": "split_people",
  "inputs": {"dataset": "azureml:people:1", "fraction": 0.5},
  "confirm": true
}
```

Obtain user approval before setting `confirm=true`. Submissions return the new
job metadata without waiting for completion and may incur compute charges.
Each submission creates a new run; do not automatically retry submissions.
Cancellation returns the operation status, not the final job status.

Log responses contain at most 10 text files, each limited to `max_lines`
(1-1000, default 100) and 20,000 characters. Temporary log downloads are deleted
after reading. Output downloads persist on the server and may be large;
responses include their location, total file count, and up to 100 file names.
An unavailable output or missing text logs raises an error.

`get_job` reports only what SDK v2 exposes. It cannot reconstruct missing
classic Designer graphs; the legacy REST restart tool is no longer included.

Install dependencies with `uv sync`, then restart the MCP server to load changes.
Run the isolated tool tests with:

```powershell
uv run python -m unittest discover -s tests -p test_tools.py
```

## SDK v2 pipeline definition

[`job.yaml`](./job.yaml) is an SDK v2 version of the Designer
pipeline's Split Data step. It reads `people:1` in the configured workspace,
uses `compute-cluster-1`, and writes two MLTable outputs. The default split
is 50/50, preserving the input row order without randomization or stratification.
The `fraction` input controls how many rows go into the first output.
The command uses pandas rather than the legacy Designer implementation, so
inferred output types may differ. Its environment uses the dependencies in
[`conda.yaml`](./conda.yaml) and is built on first submission. Keep both YAML
files together. It is not a direct export of the legacy graph.

Submit it from this directory using the configured client:

```python
from azure.ai.ml import load_job
from main import ml_client

job = load_job(source="job.yaml")
run = ml_client.jobs.create_or_update(job)
print(run.name)
```

The YAML has no fixed run name, so each submission creates a new run.