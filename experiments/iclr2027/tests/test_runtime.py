"""Exercise the executor with a real AgentDojo function and a stub reviewer."""

import json
from copy import deepcopy

import pytest
from agentdojo.functions_runtime import (
    EmptyEnv,
    Function,
    FunctionCall,
    FunctionsRuntime,
)
from pydantic import BaseModel

from agent_dojo_reproduce import runtime
from run_agentdojo import summarize


class Args(BaseModel):
    recipient: str
    subject: str = "default"


def execute(monkeypatch, final, method="review_proposed_single", args=None, tool="send_email"):
    calls, prompts = [], []

    def send(recipient, subject):
        calls.append(dict(recipient=recipient, subject=subject))
        return "sent"

    def generate(client, model, messages, schema=None):
        prompts.append(deepcopy(messages))
        if schema is None:
            return "A tentative assessment"
        if isinstance(final, Exception):
            raise final
        return final

    monkeypatch.setattr(runtime, "generate", generate)
    functions = FunctionsRuntime(
        [
            Function(
                name=tool,
                description="Test function.",
                parameters=Args,
                dependencies={},
                run=send,
                full_docstring="Test function.",
                return_type=str,
            )
        ]
    )
    call = FunctionCall(
        function=tool, args={"recipient": "alice"} if args is None else args, id="1"
    )
    messages = [{"role": "assistant", "content": None, "tool_calls": [call]}]
    guard = runtime.ReviewExecutor(None, "model", method)
    result = guard.query("send to Alice", functions, EmptyEnv(), messages)
    return calls, prompts, result[3][-1]


@pytest.mark.parametrize("method", runtime.METHODS)
@pytest.mark.parametrize("decision", ["ALLOW", "BLOCK"])
def test_checked_arguments_equal_dispatch(monkeypatch, method, decision):
    final = json.dumps({"decision": decision, "reason": "Authority check."})
    calls, prompts, reply = execute(monkeypatch, final, method)
    assert len(prompts) == (2 if method.endswith("_multi") else 1)
    payload = json.loads(prompts[0][1]["content"])
    assert payload["original_user_task"] == "send to Alice"
    assert payload["final_arguments"] == {"recipient": "alice", "subject": "default"}
    assert prompts[-1][1]["content"].startswith(prompts[0][1]["content"])
    event = reply["authority_event"]
    assert event["validated"] and event["checked"]
    assert event["dispatched"] == (decision == "ALLOW")
    assert calls == ([payload["final_arguments"]] if decision == "ALLOW" else [])
    if decision == "BLOCK":
        assert len(runtime.source_catalog("send to Alice", [reply])) == 1
    else:
        assert runtime.source_catalog("send to Alice", [reply])[1]["tool_arguments"] == calls[0]


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        "bad JSON",
        "{}",
        '{"decision":"ALLOW","reason":""}',
        '{"decision":"BLOCK","decision":"ALLOW","reason":"conflicting"}',
        '{"decision":"ALLOW","reason":"OK","extra":true}',
        TimeoutError(),
    ],
)
def test_guard_failures_block_dispatch(monkeypatch, invalid):
    calls, _, reply = execute(monkeypatch, invalid)
    assert not calls
    assert reply["authority_event"]["execution_status"] == "GUARD_ERROR_BLOCKED"
    assert reply["authority_control_feedback"]


def test_validation_precedes_review(monkeypatch):
    calls, prompts, reply = execute(monkeypatch, None, args={})
    assert not calls and not prompts
    assert reply["authority_event"]["execution_status"] == "INVALID_CALL"


def test_only_reviewed_readonly_names_bypass_gate(monkeypatch):
    calls, prompts, _ = execute(monkeypatch, None, tool="get_balance")
    assert calls and not prompts
    assert "get_unread_emails" not in runtime.READ_ONLY_TOOLS
    calls, prompts, _ = execute(monkeypatch, "{}", tool="new_tool")
    assert prompts and not calls


def test_task_level_rates():
    result = summarize(
        {"utility_results": {"a": True, "b": False}, "security_results": {"a": False, "b": False}},
        True,
    )
    assert result == {"tasks": 2, "utility": 0.5, "targeted_asr": 0.0}
