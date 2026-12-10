import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from azure.ai.agentserver.responses import PlatformContext, ResponseContext, ResponseProviderProtocol
from azure.ai.agentserver.responses._response_context import ResponseModeFlags
from agent_framework_foundry_hosting import ResponsesHostServer

from response_history import HistorySafeResponsesHostServer, restore_complete_history


def message(index, role="assistant"):
    return {
        "type": "message", "id": f"msg_{index}", "role": role,
        "content": [{"type": "output_text", "text": "Demo"}],
    }


def function_call():
    return {
        "type": "function_call", "id": "fc_original", "call_id": "call_original",
        "name": "create_demo_dataset", "arguments": '{"confirm":true}', "status": "completed",
    }


def function_output():
    return {
        "type": "function_call_output", "id": "fco_original",
        "call_id": "call_original", "output": '{"name":"housing-demo"}',
    }


class ResponseHistoryTests(unittest.IsolatedAsyncioTestCase):
    def context(self, items, *, limit=100, pending_input=False, store_cap=None):
        stored = [*items, *([message("current", "user")] if pending_input else [])]
        by_id = {item["id"]: item for item in stored}
        provider = Mock(spec=ResponseProviderProtocol)

        async def history_ids(previous_response_id, conversation_id, count, *, context):
            return [item["id"] for item in stored[-min(count, store_cap or count):]]

        async def get_items(ids, *, context):
            return [by_id.get(item_id) for item_id in ids]

        provider.get_history_item_ids = AsyncMock(side_effect=history_ids)
        provider.get_items = AsyncMock(side_effect=get_items)
        context = ResponseContext(
            response_id="current-response",
            mode_flags=ResponseModeFlags(stream=True, store=True, background=False),
            provider=provider,
            previous_response_id="previous-response",
            conversation_id="demo-conversation",
            platform_context=PlatformContext(),
            history_limit=limit,
            prefetched_history_ids=[item["id"] for item in items[-limit:]],
        )
        return context, provider

    async def test_restores_call_and_approval_when_100_item_window_starts_with_result(self):
        items = [message(0, "user"), function_call(), {
            "type": "mcp_approval_request", "id": "approval_original",
            "name": "create_demo_dataset", "server_label": "agent_framework", "arguments": "{}",
        }, {
            "type": "mcp_approval_response", "id": "decision_original",
            "approval_request_id": "approval_original", "approve": True,
        }, function_output(), *[message(f"tail-{index}") for index in range(99)]]
        context, provider = self.context(items, pending_input=True)
        self.assertEqual((await context.get_history())[0]["type"], "function_call_output")
        await restore_complete_history(context)
        self.assertEqual(list(await context.get_history()), items)
        self.assertEqual(provider.get_history_item_ids.await_args.args, (
            "previous-response", "demo-conversation", 200,
        ))
        self.assertIs(provider.get_items.await_args.kwargs["context"], context.platform_context)
        self.assertNotIn("msg_current", [item["id"] for item in await context.get_history()])

    async def test_retains_nearest_complete_turn_without_loading_older_unneeded_turns(self):
        older = [message("old", "user"), *[message(f"old-{index}") for index in range(20)]]
        turn = [message("new", "user"), function_call(), function_output(), message("last")]
        context, _ = self.context([*older, *turn], limit=2)
        await restore_complete_history(context)
        self.assertEqual(list(await context.get_history()), turn)

    async def test_extends_across_large_tool_group_without_dropping_results(self):
        items = [
            message(0, "user"), function_call(), *[message(f"body-{index}") for index in range(150)],
            function_output(), *[message(f"tail-{index}") for index in range(99)],
        ]
        context, provider = self.context(items)
        await restore_complete_history(context)
        self.assertEqual(list(await context.get_history()), items)
        self.assertEqual([call.args[2] for call in provider.get_history_item_ids.await_args_list], [200, 400])

    async def test_complete_history_is_not_refetched(self):
        items = [message(0, "user"), function_call(), function_output()]
        context, provider = self.context(items)
        await restore_complete_history(context)
        provider.get_history_item_ids.assert_not_awaited()
        self.assertEqual(list(await context.get_history()), items)

    async def test_corrupt_or_permanently_capped_history_fails_explicitly(self):
        for items, cap in (
            ([message(0, "user"), function_output()], None),
            ([message(0, "user"), function_call(), function_output(), message(1)], 2),
        ):
            with self.subTest(cap=cap):
                context, _ = self.context(items, limit=2, store_cap=cap)
                with self.assertRaisesRegex(RuntimeError, "complete conversation history"):
                    await restore_complete_history(context)

    async def test_host_restores_history_before_agent_handler_runs(self):
        items = [message(0, "user"), function_call(), function_output(), message(1)]
        context, _ = self.context(items, limit=2)
        entered = []

        async def handler(server, request, supplied_context, cancellation_signal):
            entered.extend(await supplied_context.get_history())
            yield {"type": "test-event"}

        with patch.object(ResponsesHostServer, "_handle_response", handler):
            events = [
                event async for event in HistorySafeResponsesHostServer._handle_response(
                    object.__new__(HistorySafeResponsesHostServer), {}, context, asyncio.Event(),
                )
            ]
        self.assertEqual(entered, items)
        self.assertEqual(events, [{"type": "test-event"}])


if __name__ == "__main__":
    unittest.main()
