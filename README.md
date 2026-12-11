# Azure ML Agent with a Bundled MCP Server

A Microsoft Agent Framework agent hosted on Microsoft Foundry using the
Responses protocol. The agent uses the Azure ML MCP server in this repository
instead of locally defined Python tools.

## How it works

The [agent](src/agent-framework-agent-with-local-tools-responses/main.py) uses
`FoundryChatClient` and `ResponsesHostServer`. Its `MCPStdioTool` starts
[`mlstudio-mcp-server/main.py`](mlstudio-mcp-server/main.py) as a child process
inside the same container and discovers its Azure ML tools over stdio. The MCP
server does not expose a network port. The hosting server manages the agent and
MCP connection lifecycle.

The host includes a compatibility adapter for the installed Responses SDK's
100-item history window. It expands a truncated prefix to the nearest complete
user turn, retaining function calls, their results, and approval decisions
together. This avoids orphan tool-result errors during longer Inspector demos.
It preserves the SDK-selected storage provider and tenant scope, does not
replay tools, and does not change stored history. If the required items are
missing or cannot be recovered within 10,000 items, it fails explicitly rather
than dropping results or retrying operations.

The agent and MCP server have separate locked Python environments because they
use different MCP SDK major versions. The child process inherits the agent's
environment, including workspace settings and Azure managed identity settings.
Locally, both processes use `DefaultAzureCredential`; in Foundry, give the hosted
agent's identity the Azure ML permissions needed for the tools it will use.

Tools cover workspace discovery, compute, components, data assets, pipelines,
and a complete CPU linear-regression demonstration: synthetic data creation,
training, held-out quality reporting, MLflow model registration, and online or
batch publication. See the [MCP server documentation](mlstudio-mcp-server/README.md)
for tool contracts and limits. Mutations and inference require tool approval as
well as `confirm=true`; do not automatically retry submissions. Pipeline
validation also requires approval because it can create anonymous assets.

## Local setup

Install Python 3.13, [uv](https://docs.astral.sh/uv/getting-started/installation/)
0.11.7 or later, and the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli).
From the repository root, synchronize both environments:

```powershell
Push-Location mlstudio-mcp-server
uv sync --frozen
Pop-Location
Push-Location src\agent-framework-agent-with-local-tools-responses
uv sync --frozen
Copy-Item .env.example .env
Pop-Location
```

Fill in the agent's `.env` file:

| Variable | Value |
| --- | --- |
| `FOUNDRY_PROJECT_ENDPOINT` | Foundry project endpoint |
| `AZURE_AI_MODEL_DEPLOYMENT_NAME` | Existing model deployment name |
| `ML_MCP_AZURE_SUBSCRIPTION_ID` | Azure ML workspace subscription ID |
| `ML_MCP_AZURE_RESOURCE_GROUP` | Azure ML workspace resource group |
| `ML_MCP_AZURE_ML_WORKSPACE` | Azure ML workspace name |

The agent forwards these settings to the child process. An existing MCP server
`.env` can also be used for workspace settings when they are not set by the agent.
Do not commit either `.env` file.

When using `azd ai agent run`, also configure the workspace settings in the
active local azd environment:

```powershell
azd env set ML_MCP_AZURE_SUBSCRIPTION_ID "<workspace-subscription-id>"
azd env set ML_MCP_AZURE_RESOURCE_GROUP "<workspace-resource-group>"
azd env set ML_MCP_AZURE_ML_WORKSPACE "<workspace-name>"
```

The service environment in `azure.yaml` takes precedence over `.env`. Unset azd
workspace settings can be injected as empty strings, which `load_dotenv()` does
not replace. Restart the agent after changing these settings.

Sign in with `az login`, then start the agent:

```powershell
Push-Location src\agent-framework-agent-with-local-tools-responses
uv run --no-sync python main.py
Pop-Location
```

The Responses server listens on `http://localhost:8088`. With the Foundry azd
extension installed, invoke it from the repository root:

```powershell
azd ai agent invoke --local "List the approved Azure ML pipeline templates."
```

Alternatively, after synchronizing both environments, start the agent and Agent
Inspector from the repository root with `azd ai agent run`. Use `--no-client`
only for terminal-only operation. The configured `startupCommand` uses the
agent's Python environment for local development.

## Model lifecycle demo

In Inspector, start with:

> Create a synthetic housing dataset and train a CPU linear regression to
> predict price. Show held-out MAE, RMSE and R2 against a mean baseline, then
> help me register and publish it. Ask before creating resources or spending
> compute, and use unique demo resource names.

The agent can use an existing CPU cluster or offer to create a one-node,
scale-to-zero demo cluster. It submits fixed training code, not generated shell
commands or arbitrary Python. Dataset inspection is limited to small CSV files;
existing `people` MLTable assets are not inputs to this regression template.
After evaluation, choose online, batch, or both. Online publication uses
Entra authentication and includes a separate, approved traffic assignment and
sample prediction. Batch publication creates a scoring job on the CPU cluster;
the agent can report its predictions when it finishes.

Training and deployment are asynchronous and can take several minutes,
especially while the first environment image builds. A submitted operation is
not proof that the resource is ready. Region/SKU availability, quota, network
access, and Azure RBAC still apply. The identity needs workspace job/asset and
endpoint/deployment permissions; deployment may also require resource-group
ARM deployment permissions. Dataset inspection uses keyless Blob access and
therefore needs Storage Blob Data Reader (or equivalent) on the source storage.

**Costs:** online deployments keep charging while idle. After the demo, approve
deletion of the online/batch endpoints and, once jobs finish, the demo compute.
Batch endpoint deletion does not cancel already submitted jobs. Registered
data/models and job artifacts remain and may incur storage charges.

## Container deployment

Install the [Azure Developer CLI](https://learn.microsoft.com/azure/developer/azure-developer-cli/install-azd)
and its Foundry extension, then authenticate with `azd auth login`.

[`azure.yaml`](azure.yaml) uses container deployment with a remote ACR build,
rather than code deployment, so both Python environments and the sibling MCP
server source are included. The Docker build context is the repository root;
the Dockerfile remains in the agent source directory. No local Docker engine
is needed for remote builds. The azd environment must be provisioned for
container hosting, including an Azure Container Registry.

The azd project name, agent service key, and service `name` are all
`mlstudio-agent`. Keep the service key and service name aligned
and retain the service's source-directory `project` path; a second service with
`project: .` would look for a Dockerfile at the repository root.

Set the three `ML_MCP_*` workspace variables and
`AZURE_AI_MODEL_DEPLOYMENT_NAME` in the active azd environment before running
`azd deploy`; the agent service forwards them into the container. Foundry
provides `FOUNDRY_PROJECT_ENDPOINT` and the runtime identity. A developer's local
Azure CLI login is not available inside the deployed container.

See [Deploy a hosted agent](https://learn.microsoft.com/azure/foundry/agents/how-to/deploy-hosted-agent)
for provisioning and deployment details. To build the image locally with Docker:

```powershell
docker build -f src\agent-framework-agent-with-local-tools-responses\Dockerfile .
```

## Tests

After synchronizing both environments, run the agent integration tests from the
agent source directory:

```powershell
uv run --no-sync python -m unittest discover -s tests -p "test_*.py"
```

They start the real MCP subprocess, discover tools, call the local template
catalog, and check mutation confirmation without making Azure API calls. History
tests cover the 100-item boundary, approvals, and incomplete/corrupt history. The MCP
server's own isolated tests run from `mlstudio-mcp-server`:

```powershell
uv run --no-sync python -m unittest discover -s tests -p "test*tools.py"
```

To exercise actual local training, MLflow export/reload and prediction without
calling Azure, install the optional test group in the server directory and run:

```powershell
uv sync --frozen --group demo-test
uv run --no-sync python -m unittest discover -s tests -p "test_*.py"
```

The training environment is separate from the MCP runtime; production/container
startup does not install scikit-learn or MLflow into the server environment.

## MCP source provenance

The MCP server is regular tracked source, not a Git submodule. It was originally
imported from [revision 520cb351](https://github.com/sbiryukov_microsoft/mlstudio-mcp-server/commit/520cb351d3b6b9ec3eadaf1d38dc62fc14b16c20).
Maintain future changes in this repository; no submodule initialization is needed.
