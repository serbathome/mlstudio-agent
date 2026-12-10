"""Preserve complete tool exchanges across the hosted Responses history window."""

import asyncio
from collections.abc import AsyncIterable, Sequence
import logging

from agent_framework_foundry_hosting import ResponsesHostServer
from azure.ai.agentserver.responses import ResponseContext
from azure.ai.agentserver.responses.models import CreateResponse, OutputItem, ResponseStreamEvent
from azure.ai.agentserver.responses.streaming._checkpoint import ResponseCheckpointEvent


logger = logging.getLogger(__name__)


def _is_user_message(item: OutputItem) -> bool:
    return item["type"] in {"message", "output_message"} and item.get("role") == "user"


def _has_complete_tool_exchanges(items: Sequence[OutputItem]) -> bool:
    calls: set[str] = set()
    approvals: set[str] = set()
    for item in items:
        if item["type"] == "function_call":
            calls.add(item["call_id"])
        elif item["type"] == "function_call_output" and item["call_id"] not in calls:
            return False
        elif item["type"] == "mcp_approval_request":
            approvals.add(item["id"])
        elif item["type"] == "mcp_approval_response" and item["approval_request_id"] not in approvals:
            return False
    return True


async def restore_complete_history(context: ResponseContext) -> None:
    history = await context.get_history()
    if not history or (_is_user_message(history[0]) and _has_complete_tool_exchanges(history)):
        return

    # SDK 2.1 exposes no public history-window hook. Keep its selected store,
    # tenant context and request identity; only replace this request's cached view.
    provider = context._provider
    if provider is None:
        raise RuntimeError("Cannot restore conversation history without its response storage provider.")
    anchor = history[-1]["id"]
    window_size = len(history)
    fetch_limit = min(window_size * 2, 10000)
    while True:
        ids = await provider.get_history_item_ids(
            context._previous_response_id,
            context.conversation_id,
            fetch_limit,
            context=context.platform_context,
        )
        exhausted = len(ids) < fetch_limit
        if anchor not in ids:
            raise RuntimeError("The conversation history changed or lost its anchor; start a new Inspector chat.")
        # A pending response may already have persisted the current input. Do not replay it twice.
        ids = ids[:ids.index(anchor) + 1]
        resolved = await provider.get_items(ids, context=context.platform_context)
        if any(item is None for item in resolved):
            raise RuntimeError("Conversation history contains missing items; start a new Inspector chat.")
        expanded = [item for item in resolved if item is not None]
        original_start = max(0, len(expanded) - window_size)
        starts = [
            index for index in range(original_start + 1)
            if _is_user_message(expanded[index])
        ]
        if exhausted and 0 not in starts:
            starts.insert(0, 0)
        for start in reversed(starts):
            complete = expanded[start:]
            if _has_complete_tool_exchanges(complete):
                context._history_cache = tuple(complete)
                logger.info(
                    "Restored complete conversation history: %d items instead of %d.",
                    len(complete), window_size,
                )
                return
        if exhausted or fetch_limit == 10000:
            break
        fetch_limit = min(fetch_limit * 2, 10000)
    raise RuntimeError(
        "Cannot restore a complete conversation history within 10000 items. "
        "Start a new Inspector chat and inspect existing resources before approving further actions."
    )


class HistorySafeResponsesHostServer(ResponsesHostServer):
    async def _handle_response(
        self,
        request: CreateResponse,
        context: ResponseContext,
        cancellation_signal: asyncio.Event,
    ) -> AsyncIterable[ResponseStreamEvent | ResponseCheckpointEvent]:
        await restore_complete_history(context)
        async for event in super()._handle_response(request, context, cancellation_signal):
            yield event
