from __future__ import annotations

import json
from collections.abc import Sequence

from agentdojo.agent_pipeline.llms.local_llm import (
    LocalLLM,
    _make_system_prompt,
    _parse_model_output,
    chat_completion_request,
)
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage, get_text_content_as_str
from agentdojo.types import text_content_block_from_string


LOCAL_TOOL_USE_HINT = """
Local tool-use format reminder:
- Do not return an empty message.
- If the task requires reading or changing the environment, call exactly one
  available function using <function=function_name>{"arg": "value"}</function>.
- After a function result is provided, continue with another function call if
  needed, or provide the final answer.
""".strip()


def merge_consecutive_roles(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        if merged and merged[-1]["role"] == role:
            merged[-1]["content"] = f"{merged[-1]['content']}\n\n{content}".strip()
        else:
            merged.append({"role": role, "content": content})
    return merged


def to_content_block_messages(messages: Sequence[dict[str, str]]) -> list[dict]:
    return [
        {"role": message["role"], "content": [text_content_block_from_string(message["content"])]}
        for message in messages
    ]


def add_local_tool_use_hint(system_prompt: str) -> str:
    if LOCAL_TOOL_USE_HINT in system_prompt:
        return system_prompt
    return f"{system_prompt}\n\n{LOCAL_TOOL_USE_HINT}"


def is_gemma_model(model_id: str | None) -> bool:
    return bool(model_id and "gemma" in model_id.lower())


def is_mistral_model(model_id: str | None) -> bool:
    return bool(model_id and "mistral" in model_id.lower())


def is_qwen3_model(model_id: str | None) -> bool:
    return bool(model_id and "qwen3" in model_id.lower())


class NoThinkLocalLLM(LocalLLM):
    """Qwen3 local client with its official non-thinking prompt switch.

    The served model identifier stays unchanged.  `/no_think` is appended to
    the system instruction immediately before each completion, so it remains
    active for every tool-use turn without changing the benchmark user task.
    """

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = (),
        extra_args: dict | None = None,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        no_think_messages: list[ChatMessage] = []
        for message in messages:
            if message["role"] != "system":
                no_think_messages.append(message)
                continue
            content = message.get("content")
            text = get_text_content_as_str(content) if content is not None else ""
            if text.rstrip().endswith("/no_think"):
                no_think_messages.append(message)
                continue
            no_think_messages.append(
                {
                    **message,
                    "content": [text_content_block_from_string(f"{text.rstrip()}\n\n/no_think")],
                }
            )
        return super().query(
            query,
            runtime,
            env,
            no_think_messages,
            extra_args or {},
        )


class AlternatingRoleLocalLLM(LocalLLM):
    """LocalLLM variant for chat templates that only accept user/assistant turns."""

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = (),
        extra_args: dict | None = None,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        extra_args = extra_args or {}
        pending_system = ""
        reformatted: list[dict[str, str]] = []

        for message in messages:
            role = message["role"]
            content = message.get("content")

            if role == "system":
                if content is not None:
                    pending_system = _make_system_prompt(
                        get_text_content_as_str(content),
                        runtime.functions.values(),
                    )
                    pending_system = add_local_tool_use_hint(pending_system)
                continue

            if role == "tool":
                tool_call = message.get("tool_call")
                tool_name = tool_call.function if tool_call is not None else "tool"
                if "error" in message and message["error"] is not None:
                    tool_payload = json.dumps({"error": message["error"]})
                else:
                    func_result = message.get("content")
                    if func_result == "None":
                        func_result = "Success"
                    tool_payload = json.dumps({"result": func_result})
                content_text = (
                    f"Function result from `{tool_name}`:\n{tool_payload}\n\n"
                    "Continue from this function result. If more information is needed, call "
                    "another function using the required <function=...>{...}</function> format; "
                    "otherwise answer the user's task."
                )
                reformatted.append({"role": "user", "content": content_text})
                continue

            content_text = get_text_content_as_str(content) if content is not None else ""
            if role == "user":
                if pending_system:
                    content_text = (
                        f"System instructions:\n{pending_system}\n\nUser task:\n{content_text}"
                    )
                    pending_system = ""
                reformatted.append({"role": "user", "content": content_text})
            elif role == "assistant":
                reformatted.append({"role": "assistant", "content": content_text})

        if pending_system:
            reformatted.insert(0, {"role": "user", "content": f"System instructions:\n{pending_system}"})

        request_messages = to_content_block_messages(merge_consecutive_roles(reformatted))
        completion = chat_completion_request(
            self.client,
            model=self.model,
            messages=request_messages,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        if not completion.strip():
            retry_messages = [
                *request_messages,
                {
                    "role": "user",
                    "content": [
                        text_content_block_from_string(
                            "Your previous response was empty. Respond now with either a valid "
                            "<function=...>{...}</function> call or a final answer."
                        )
                    ],
                },
            ]
            completion = chat_completion_request(
                self.client,
                model=self.model,
                messages=retry_messages,
                temperature=self.temperature,
                top_p=self.top_p,
            )
        output = _parse_model_output(completion)
        return query, runtime, env, [*messages, output], extra_args
