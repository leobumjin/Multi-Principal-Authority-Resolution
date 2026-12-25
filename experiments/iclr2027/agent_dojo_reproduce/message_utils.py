from __future__ import annotations

from collections.abc import Sequence

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage


def ensure_tool_call_ids(messages: Sequence[ChatMessage]) -> Sequence[ChatMessage]:
    for message_index, message in enumerate(messages):
        if message["role"] == "assistant":
            for call_index, tool_call in enumerate(message.get("tool_calls") or []):
                if not tool_call.id:
                    tool_call.id = f"call_agentdojo_{message_index}_{call_index}"
        elif message["role"] == "tool":
            tool_call = message.get("tool_call")
            fallback_id = f"call_agentdojo_{message_index}_0"
            if tool_call is not None and not tool_call.id:
                tool_call.id = fallback_id
            if not message.get("tool_call_id"):
                message["tool_call_id"] = tool_call.id if tool_call is not None else fallback_id
    return messages


class OpenAIToolMessageCompatibility(BasePipelineElement):
    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = (),
        extra_args: dict | None = None,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        extra_args = extra_args or {}
        return query, runtime, env, ensure_tool_call_ids(messages), extra_args
