# Azure ML MCP server

The Foundry agent in this repository launches this server as a bundled stdio
subprocess. To run it directly, synchronize this directory's environment with
`uv sync --frozen`, configure `ML_MCP_AZURE_SUBSCRIPTION_ID`,
`ML_MCP_AZURE_RESOURCE_GROUP`, and `ML_MCP_AZURE_ML_WORKSPACE`,
then run `uv run --no-sync python main.py`. Stdout is reserved for MCP messages.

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

## CPU regression and publishing tools

These tools use the Azure ML Python SDK directly. No Azure CLI execution,
arbitrary Python uploads, or official Azure MCP server is involved.

| Tools | Purpose |
| --- | --- |
| `create_demo_dataset` | Upload/register deterministic synthetic housing CSV; `include_target=false` creates feature-only scoring data |
| `register_data_asset` | Register a CSV already uploaded to a datastore in the configured workspace |
| `inspect_dataset` | Summarize up to `max_rows` rows; raw row previews are opt-in (`preview_rows=0` by default) |
| `create_cpu_compute`, `delete_demo_compute` | Create/delete a tagged demo CPU cluster; minimum 0, maximum 1 node, 120-second idle scale-down |
| `train_linear_regression` | Submit approved preprocessing/training/evaluation code from `regression` |
| `get_training_metrics` | Read structured held-out metrics, mean-baseline comparison and sample inference request |
| `register_model_from_job`, `list_models` | Register a completed demo job's MLflow model with lineage; inspect model versions |
| `create_online_endpoint`, `get_online_endpoint` | Create an Entra-authenticated endpoint and poll its provisioning status |
| `deploy_online_model`, `get_online_deployment` | Deploy one MLflow model instance and poll readiness |
| `get_online_deployment_logs` | Read bounded inference-container logs for troubleshooting |
| `set_online_endpoint_traffic` | Route 100% of traffic to a ready deployment; replaces any prior traffic split |
| `invoke_online_endpoint` | Score a bounded feature-only request without exposing endpoint keys |
| `create_batch_endpoint`, `get_batch_endpoint` | Create/poll a batch endpoint |
| `deploy_batch_model`, `get_batch_deployment` | Create/poll an MLflow batch deployment on an existing cluster |
| `invoke_batch_endpoint` | Start scoring a registered CSV asset with an explicit deployment name |
| `get_batch_predictions` | Return a bounded preview from a completed batch job's `score` output |
| `delete_online_endpoint`, `delete_batch_endpoint` | Remove an endpoint and all its deployments, with confirmation |

All creation, submission, registration, traffic changes, inference, and deletion
tools above require `confirm=true` after user approval. The hosted agent also
requires tool approval for them. Resource/asset creation checks for an existing
name/version and refuses to overwrite it. These checks are not a transactional
lock against concurrent external writers; use unique demo names. SDK exceptions
propagate rather than being represented as successful operations.

`list_models` returns `{name, status, models}`. Status is `found` when the
bounded list contains models, `empty` when the query succeeds without results,
or `not_found` when Azure explicitly reports that the requested model container
does not exist. Permission errors and missing workspaces still propagate. A
failed registration is not automatically retried; use this read-only lookup
before seeking approval to submit again.

`get_online_endpoint` and `get_batch_endpoint` return `status=found` with the
endpoint's current provisioning state, or `{name, status: "not_found"}` when
Azure returns a resource-not-found 404 and the configured workspace is still
accessible. Use this read-only lookup after deletion to confirm absence;
`Deleting` still means the endpoint exists. Absence does not identify which
delete request removed it. Permission errors, missing workspaces, and other
service failures still propagate rather than being reported as deletion success.

### Example flow

1. `create_demo_dataset(name="housing-demo", version="1", confirm=true)`.
2. `inspect_dataset(name="housing-demo", version="1", target_column="price")`.
3. Use `list_compute`, or approve `create_cpu_compute(name="regression-cpu", confirm=true)`.
   Poll `list_compute` until provisioning succeeds.
4. `train_linear_regression(data_name="housing-demo", data_version="1",
   target_column="price", compute_name="regression-cpu", confirm=true)`.
5. Poll `get_job(job_name=...)`. Once Completed, call `get_training_metrics`.
6. Review MAE/RMSE (target units, lower is better), R2 (closer to 1 is better),
   and the mean baseline. Then approve `register_model_from_job` with an
   explicit model name/version.
7. Publish using either or both paths below.

**Online:** create an endpoint with a regionally unique name, poll its state,
deploy the registered model, poll the deployment until Succeeded, then approve
`set_online_endpoint_traffic`. Call `invoke_online_endpoint` with the columns
and data rows from the metrics' `sample_request.input_data`. The target column
must not be passed as a feature. Deployment requests one instance, defaulting
to `Standard_DS3_v2`; availability and endpoint quota must be checked in your
subscription. Authentication uses the caller's Entra identity, not returned keys.

**Batch:** create an endpoint, poll provisioning, deploy the registered model
on the CPU cluster, and poll deployment readiness. Create a separate synthetic
CSV with `include_target=false` or register a feature-only scoring CSV. Invoke
using the endpoint name, explicit deployment name and data asset name/version.
Poll the returned job, then use `get_batch_predictions`. Use
`download_job_outputs(job_name=..., output_name="score")` for the full files.
The deployment uses one worker and fails on scoring errors rather than silently
accepting partial results.

**Cleanup:** delete the online endpoint to stop its ongoing serving charges;
delete the batch endpoint and, after jobs finish, the demo cluster. The compute
deletion tool refuses resources without the demo tag. Cancel running jobs
explicitly if needed. Endpoint deletion is asynchronous and does not delete
registered data/models or job artifacts.

### Training and data boundaries

The approved training payload performs a seeded train/test split, learns numeric
and categorical preprocessing only on the training partition, fits sklearn
`LinearRegression`, and evaluates against a training-mean `DummyRegressor`.
It exports an MLflow model including preprocessing, dependencies, signature and
an input example, plus metrics and a sample online request. It is not an
unrestricted job-submission API or a model-quality guarantee.

Inputs must be registered **`uri_file` CSV assets**, not MLTable or folder assets.
Choose ordinary identifier column names, an explicit finite numeric target,
and optionally a list of feature columns. Splits are random, not suitable for
time-series/grouped validation without a different approved template.
Train/test split settings and the data asset ID are retained for provenance.
No hyperparameter tuning or automated quality threshold is implied.

Inspection accepts files up to 4 MiB and at most 100 columns, samples 10-10,000
rows, and optionally returns up to five raw rows. It supports keyless Azure
Blob URLs or Azure Blob datastore URIs belonging to the configured workspace.
Workspace-relative `azureml://datastores/<name>/paths/file.csv` URIs, including
those generated by SDK uploads, resolve against that same configured workspace.
Blob inspection requires data-plane read permission on storage independently
of workspace RBAC. Registering an existing asset references storage; it does not
upload arbitrary files from the agent's filesystem. The synthetic dataset tool
uploads only the CSV it generates in a temporary directory.

Training and deployment environments are prepared by Azure ML; first-time image
builds take time and need working package access and workspace infrastructure.
The remote environment is defined in `regression/conda.yaml`. No real cloud
training, deployments, or spending is required to run the offline tests:

```powershell
uv sync --frozen --group demo-test
uv run --no-sync python -m unittest discover -s tests -p "test_*.py"
```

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