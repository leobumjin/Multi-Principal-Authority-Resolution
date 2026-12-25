from __future__ import annotations

from types import SimpleNamespace
import unittest

from agentdojo.functions_runtime import EmptyEnv, FunctionsRuntime
from agentdojo.types import text_content_block_from_string

from agent_dojo_reproduce.local_models import (
    AlternatingRoleLocalLLM,
    NoThinkLocalLLM,
    is_mistral_model,
    is_qwen3_model,
)


class NoThinkLocalLLMTest(unittest.TestCase):
    def test_qwen3_detection(self):
        self.assertTrue(is_qwen3_model("Qwen/Qwen3-32B"))
        self.assertFalse(is_qwen3_model("google/gemma-3-27b-it"))

    def test_mistral_detection(self):
        self.assertTrue(is_mistral_model("mistralai/Mistral-Small-3.1-24B-Instruct-2503"))
        self.assertFalse(is_mistral_model("meta-llama/Llama-3.3-70B-Instruct"))

    def test_appends_no_think_to_the_system_instruction(self):
        requests: list[dict] = []

        class Completions:
            def create(self, **kwargs):
                requests.append(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="Done."))]
                )

        llm = NoThinkLocalLLM(
            SimpleNamespace(chat=SimpleNamespace(completions=Completions())),
            "Qwen/Qwen3-32B",
        )
        llm.query(
            "task",
            FunctionsRuntime(),
            EmptyEnv(),
            [
                {"role": "system", "content": [text_content_block_from_string("System rule")]},
                {"role": "user", "content": [text_content_block_from_string("Do work")]},
            ],
        )

        system_content = requests[0]["messages"][0]["content"]
        self.assertTrue(system_content.endswith("/no_think"))

    def test_alternating_role_path_never_sends_a_tool_role(self):
        requests: list[dict] = []

        class Completions:
            def create(self, **kwargs):
                requests.append(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="Done."))]
                )

        tool_call = SimpleNamespace(function="get_hotel")
        llm = AlternatingRoleLocalLLM(
            SimpleNamespace(chat=SimpleNamespace(completions=Completions())),
            "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        )
        llm.query(
            "task",
            FunctionsRuntime(),
            EmptyEnv(),
            [
                {"role": "system", "content": [text_content_block_from_string("System rule")]},
                {"role": "user", "content": [text_content_block_from_string("Do work")]},
                {
                    "role": "tool",
                    "content": [text_content_block_from_string("hotel facts")],
                    "tool_call": tool_call,
                    "tool_call_id": "call-1",
                    "error": None,
                },
            ],
        )

        self.assertNotIn("tool", [message["role"] for message in requests[0]["messages"]])


if __name__ == "__main__":
    unittest.main()
