import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework import MCPStdioTool
from agent_framework.exceptions import ToolExecutionException

import main


class McpIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "FOUNDRY_PROJECT_ENDPOINT": "https://example.services.ai.azure.com/api/projects/test",
                    "AZURE_AI_MODEL_DEPLOYMENT_NAME": "test-model",
                    "ML_MCP_AZURE_SUBSCRIPTION_ID": "00000000-0000-0000-0000-000000000000",
                    "ML_MCP_AZURE_RESOURCE_GROUP": "test-resource-group",
                    "ML_MCP_AZURE_ML_WORKSPACE": "test-workspace",
                },
            )
        )

    def test_host_registers_mcp_instead_of_local_tools(self):
        with patch.object(main, "ResponsesHostServer") as host:
            main.main()
        agent = host.call_args.args[0]
        self.assertEqual(len(agent.mcp_tools), 1)
        self.assertIsInstance(agent.mcp_tools[0], MCPStdioTool)
        self.assertEqual(agent.mcp_tools[0].env["ML_MCP_AZURE_ML_WORKSPACE"], "test-workspace")
        self.assertFalse(any(tool.name == "get_weather" for tool in agent.mcp_tools))
        host.return_value.run.assert_called_once_with()

    def test_missing_server_environment_has_actionable_error(self):
        with patch.object(Path, "is_file", return_value=False):
            with self.assertRaisesRegex(FileNotFoundError, "uv sync --frozen"):
                main.create_mcp_tool()

    async def test_real_stdio_discovery_execution_and_mutation_guards(self):
        async with main.create_mcp_tool() as tools:
            functions = {function.name: function for function in tools.functions}
            self.assertIn("get_workspace", functions)
            self.assertNotIn("get_weather", functions)
            self.assertEqual(functions["submit_pipeline"].approval_mode, "always_require")
            self.assertEqual(functions["cancel_job"].approval_mode, "always_require")
            for name in (
                "create_demo_dataset", "register_data_asset", "create_cpu_compute",
                "delete_demo_compute", "train_linear_regression", "register_model_from_job",
                "create_online_endpoint", "deploy_online_model", "set_online_endpoint_traffic",
                "invoke_online_endpoint", "delete_online_endpoint", "create_batch_endpoint",
                "deploy_batch_model", "invoke_batch_endpoint", "delete_batch_endpoint",
            ):
                self.assertIn(name, functions)
                self.assertEqual(functions[name].approval_mode, "always_require")
            self.assertIn("get_training_metrics", functions)
            self.assertIn("get_batch_predictions", functions)

            result = await tools.call_tool("list_pipeline_templates")
            content = result if isinstance(result, str) else next(
                item.text for item in result if item.text
            )
            template = json.loads(content)
            self.assertEqual(template["name"], "split_people")
            self.assertEqual(template["inputs"]["fraction"], 0.5)

            with self.assertRaisesRegex(ToolExecutionException, "Error executing tool cancel_job"):
                await tools.call_tool("cancel_job", job_name="not-a-real-job", confirm=False)
            with self.assertRaisesRegex(ToolExecutionException, "Error executing tool train_linear_regression"):
                await tools.call_tool(
                    "train_linear_regression", data_name="not-real", data_version="1",
                    target_column="price", compute_name="cpu", confirm=False,
                )


if __name__ == "__main__":
    unittest.main()
