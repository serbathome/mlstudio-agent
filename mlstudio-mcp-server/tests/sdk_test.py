
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
from os import environ
from dotenv import load_dotenv

load_dotenv()

subscription_id = environ.get("ML_MCP_AZURE_SUBSCRIPTION_ID")
resource_group = environ.get("ML_MCP_AZURE_RESOURCE_GROUP")
workspace = environ.get("ML_MCP_AUZRE_ML_WORKSPACE")


ml_client = MLClient(
    DefaultAzureCredential(), subscription_id, resource_group, workspace
)


def get_workspace() -> dict[str, object]:
    """Return information about the configured Azure ML workspace."""
    workspace_info = ml_client.workspaces.get(workspace)
    return {
        "name": workspace_info.name,
        "description": workspace_info.description,
        "tags": workspace_info.tags,
        "display_name": workspace_info.display_name,
        "location": workspace_info.location,
        "resource_group": workspace_info.resource_group,
        "hbi_workspace": workspace_info.hbi_workspace,
        "storage_account": workspace_info.storage_account,
        "container_registry": workspace_info.container_registry,
        "key_vault": workspace_info.key_vault,
        "application_insights": workspace_info.application_insights,
        "customer_managed_key": workspace_info.customer_managed_key,
        "image_build_compute": workspace_info.image_build_compute,
        "public_network_access": workspace_info.public_network_access,
        "network_acls": getattr(workspace_info, "network_acls", None),
        "identity": workspace_info.identity,
        "primary_user_assigned_identity": workspace_info.primary_user_assigned_identity,
        "managed_network": workspace_info.managed_network,
        "provision_network_now": getattr(workspace_info, "provision_network_now", None),
        "system_datastores_auth_mode": workspace_info.system_datastores_auth_mode,
        "enable_data_isolation": getattr(workspace_info, "enable_data_isolation", False),
        "allow_roleassignment_on_rg": getattr(workspace_info, "allow_roleassignment_on_rg", None),
        "serverless_compute": getattr(workspace_info, "serverless_compute", None),
        "workspace_hub": getattr(workspace_info, "workspace_hub", None),
        "hub_id": getattr(workspace_info, "hub_id", None),
    }

if __name__ == "__main__":
    print(get_workspace())