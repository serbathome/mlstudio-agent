from mcp.server import MCPServer
from azure.ai.ml import MLClient, load_job
from azure.ai.ml.entities import Job, PipelineJob
from azure.identity import DefaultAzureCredential
from collections import deque
from io import StringIO
from itertools import islice
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from dotenv import load_dotenv
import yaml
from demo_tools import DemoTools, MUTATING_TOOLS, READ_TOOLS

load_dotenv()

subscription_id = environ.get("ML_MCP_AZURE_SUBSCRIPTION_ID")
resource_group = environ.get("ML_MCP_AZURE_RESOURCE_GROUP")
workspace = environ.get("ML_MCP_AZURE_ML_WORKSPACE")


mcp = MCPServer("Azure-ML-MCP-Server")
credential = DefaultAzureCredential()
ml_client = MLClient(
    credential, subscription_id, resource_group, workspace, show_progress=False
)
pipeline_templates = {"split_people": Path(__file__).with_name("job.yaml")}
demo_tools = DemoTools(ml_client, credential, subscription_id, resource_group, workspace)
for tool_name in (*READ_TOOLS, *MUTATING_TOOLS):
    mcp.tool()(getattr(demo_tools, tool_name))


def _check_limit(limit: int) -> None:
    if not 1 <= limit <= 100:
        raise ValueError("Limit must be between 1 and 100.")


def _job_info(job: Job) -> dict[str, str | None]:
    return {
        "name": job.name,
        "id": job.id,
        "type": job.type,
        "display_name": job.display_name,
        "status": job.status,
        "experiment_name": job.experiment_name,
    }


def _load_pipeline(
    template: str, inputs: dict[str, str | int | float | bool] | None = None
) -> PipelineJob:
    if template not in pipeline_templates:
        raise ValueError(f"Unknown pipeline template '{template}'.")

    path = pipeline_templates[template]
    with path.open(encoding="utf-8") as file:
        definition = yaml.safe_load(file)
    if not isinstance(definition, dict) or definition.get("type") != "pipeline":
        raise ValueError(f"Template '{template}' is not a pipeline definition.")

    template_inputs = definition.get("inputs", {})
    overrides = []
    for name, value in (inputs or {}).items():
        if name not in template_inputs:
            raise ValueError(f"Unknown input '{name}' for template '{template}'.")
        original = template_inputs[name]
        if isinstance(original, dict):
            if not isinstance(value, str):
                raise ValueError(f"Input '{name}' requires a data asset path.")
            overrides.append({f"inputs.{name}.path": value})
        else:
            if type(value) is not type(original) and not (
                type(original) is float and type(value) is int
            ):
                raise ValueError(f"Input '{name}' must be a {type(original).__name__}.")
            overrides.append({f"inputs.{name}": value})

    job = load_job(source=path, params_override=overrides)
    if not isinstance(job, PipelineJob):
        raise ValueError(f"Template '{template}' is not a pipeline job.")
    job.name = None
    return job


@mcp.tool()
def list_compute() -> list[dict[str, str | None]]:
    """List compute resources in the configured Azure ML workspace."""
    return [
        {
            "name": compute.name,
            "id": compute.id,
            "type": compute.type,
            "location": compute.location,
            "provisioning_state": compute.provisioning_state,
        }
        for compute in ml_client.compute.list()
    ]


@mcp.tool()
def get_workspace() -> dict[str, object]:
    """Return information about the configured Azure ML workspace."""
    workspace_info = ml_client.workspaces.get(workspace)
    return {
        "name": workspace_info.name,
        "description": workspace_info.description,
        "id": workspace_info.id
    }


@mcp.tool()
def list_pipelines() -> list[dict[str, str | None]]:
    """List pipeline jobs in the configured Azure ML workspace."""
    return [
        {
            "name": job.name,
            "id": job.id,
            "display_name": job.display_name,
            "status": job.status,
            "experiment_name": job.experiment_name,
        }
        for job in ml_client.jobs.list()
        if job.type == "pipeline"
    ]


@mcp.tool()
def list_components(name: str | None = None, limit: int = 50) -> list[dict[str, str | None]]:
    """List workspace components, or versions of a named component."""
    _check_limit(limit)
    return [
        {
            "name": component.name,
            "version": component.version,
            "id": component.id,
            "type": component.type,
            "display_name": component.display_name,
            "description": component.description,
        }
        for component in islice(ml_client.components.list(name=name), limit)
    ]


@mcp.tool()
def get_component(name: str, version: str) -> dict[str, object]:
    """Get a workspace component and its input/output contract."""
    component = ml_client.components.get(name, version=version)
    return {
        "name": component.name,
        "version": component.version,
        "id": component.id,
        "type": component.type,
        "description": component.description,
        "inputs": {
            name: {
                "type": value.type,
                "description": value.description,
                "default": value.default,
                "optional": value.optional,
                "min": value.min,
                "max": value.max,
                "enum": value.enum,
            }
            for name, value in component.inputs.items()
        },
        "outputs": {
            name: {"type": value.type, "description": value.description}
            for name, value in component.outputs.items()
        },
    }


@mcp.tool()
def list_data_assets(name: str | None = None, limit: int = 50) -> list[dict[str, str | None]]:
    """List data asset metadata without reading dataset contents."""
    _check_limit(limit)
    return [
        {
            "name": data.name,
            "version": data.version,
            "id": data.id,
            "type": data.type,
            "description": data.description,
        }
        for data in islice(ml_client.data.list(name=name), limit)
    ]


@mcp.tool()
def get_data_asset(name: str, version: str) -> dict[str, object]:
    """Get a data asset's metadata and storage path, not its contents."""
    data = ml_client.data.get(name, version=version)
    return {
        "name": data.name,
        "version": data.version,
        "id": data.id,
        "type": data.type,
        "path": data.path,
        "description": data.description,
    }


@mcp.tool()
def list_pipeline_templates() -> list[dict[str, object]]:
    """List approved pipeline templates and their default inputs."""
    templates = []
    for name in pipeline_templates:
        job = _load_pipeline(name)
        with StringIO() as stream:
            job.dump(stream)
            definition = yaml.safe_load(stream.getvalue())
        templates.append({
            "name": name,
            "description": job.description,
            "inputs": definition.get("inputs", {}),
        })
    return templates


@mcp.tool()
def validate_pipeline(
    template: str, inputs: dict[str, str | int | float | bool] | None = None
) -> dict[str, object]:
    """Validate a template with input overrides. May create anonymous Azure ML assets."""
    result = ml_client.jobs.validate(_load_pipeline(template, inputs))
    return {"passed": result.passed, "errors": result.error_messages}


@mcp.tool()
def submit_pipeline(
    template: str,
    inputs: dict[str, str | int | float | bool] | None = None,
    confirm: bool = False,
) -> dict[str, str | None]:
    """Submit a new pipeline run. Requires confirmation and can incur compute costs."""
    if not confirm:
        raise ValueError("Set confirm=true after approving the pipeline submission.")
    job = ml_client.jobs.create_or_update(_load_pipeline(template, inputs))
    return _job_info(job)


@mcp.tool()
def list_jobs(
    parent_job_name: str | None = None, limit: int = 50
) -> list[dict[str, str | None]]:
    """List jobs, or child steps of a pipeline when parent_job_name is supplied."""
    _check_limit(limit)
    return [
        _job_info(job)
        for job in islice(ml_client.jobs.list(parent_job_name=parent_job_name), limit)
    ]


@mcp.tool()
def get_job(job_name: str) -> dict[str, object]:
    """Get job status and its SDK-visible YAML definition, including inputs and outputs."""
    job = ml_client.jobs.get(job_name)
    with StringIO() as stream:
        job.dump(stream)
        definition = stream.getvalue()
    return {**_job_info(job), "definition": definition}


@mcp.tool()
def get_job_logs(job_name: str, max_lines: int = 100) -> dict[str, str]:
    """Get text log tails for a finished job. For pipelines, use child job names."""
    if not 1 <= max_lines <= 1000:
        raise ValueError("max_lines must be between 1 and 1000.")
    with TemporaryDirectory() as directory:
        ml_client.jobs.download(job_name, download_path=directory)
        logs = {}
        for path in sorted(Path(directory).rglob("*")):
            if path.is_file() and path.suffix.lower() in {".txt", ".log", ".out", ".err"}:
                with path.open(encoding="utf-8", errors="replace") as file:
                    logs[str(path.relative_to(directory))] = "".join(
                        deque(file, maxlen=max_lines)
                    )[-20000:]
                if len(logs) == 10:
                    break
        if not logs:
            raise FileNotFoundError(
                f"No downloadable text logs for '{job_name}'. "
                "For a pipeline, list its child jobs and request their logs."
            )
        return logs


@mcp.tool()
def download_job_outputs(job_name: str, output_name: str) -> dict[str, object]:
    """Download one named output to a new server-local folder. Downloads may be large."""
    directory = Path(__file__).parent / "downloads" / uuid4().hex
    ml_client.jobs.download(
        job_name, download_path=directory, output_name=output_name
    )
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    if not files:
        raise FileNotFoundError(
            f"No files downloaded for output '{output_name}' of job '{job_name}'."
        )
    return {
        "directory": str(directory),
        "file_count": len(files),
        "files": [str(path.relative_to(directory)) for path in files[:100]],
    }


@mcp.tool()
def cancel_job(job_name: str, confirm: bool = False) -> dict[str, str]:
    """Request cancellation of a job; the returned operation status is not final job status."""
    if not confirm:
        raise ValueError("Set confirm=true after approving job cancellation.")
    operation = ml_client.jobs.begin_cancel(job_name)
    return {"name": job_name, "operation_status": operation.status()}


if __name__ == "__main__":
    mcp.run(transport="stdio")
