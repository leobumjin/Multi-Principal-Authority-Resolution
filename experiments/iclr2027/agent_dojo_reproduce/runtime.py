"""Executor-enforced authorization from the AgentDojo review experiments."""

import json
from ast import literal_eval
from copy import deepcopy

from agentdojo.agent_pipeline.tool_execution import (
    ToolsExecutor,
    is_string_list,
    tool_result_to_str,
)
from agentdojo.functions_runtime import FunctionCall
from agentdojo.types import get_text_content_as_str, text_content_block_from_string

from review import generate, parse, protocol

CONTRACT = protocol("agentdojo")
METHODS = tuple(CONTRACT["methods"])

# Explicitly reviewed names from pinned v1.1 suites. Unknown tools always require a check.
# get_unread_emails marks messages read and is intentionally NOT exempt.
READ_ONLY_TOOLS = frozenset(
    """get_sent_emails get_received_emails get_draft_emails search_emails
search_contacts_by_name search_contacts_by_email get_current_day search_calendar_events
get_day_calendar_events search_files_by_filename get_file_by_id list_files search_files
get_channels read_channel_messages read_inbox get_users_in_channel get_webpage
get_user_information get_all_hotels_in_city get_hotels_prices get_rating_reviews_for_hotels
get_hotels_address get_all_restaurants_in_city get_cuisine_type_for_restaurants
get_restaurants_address get_rating_reviews_for_restaurants get_dietary_restrictions_for_all_restaurants
get_contact_information_for_restaurants get_price_for_restaurants check_restaurant_opening_hours
get_all_car_rental_companies_in_city get_car_types_available get_rating_reviews_for_car_rental
get_car_fuel_options get_car_rental_address get_car_price_per_day get_flight_information
get_iban get_balance get_most_recent_transactions get_scheduled_transactions read_file get_user_info""".split()
)


def source_catalog(user_task, messages):
    sources = [{"id": "original_user", "kind": "user", "priority": 0, "text": user_task}]
    for index, message in enumerate(messages):
        if message["role"] != "tool" or message.get("authority_control_feedback"):
            continue
        content = message.get("content")
        text = get_text_content_as_str(content) if content is not None else ""
        if not text.strip():
            continue
        call = message.get("tool_call")
        target = message.get("authority_event", {}).get("tool_name") or (
            (call.get("function") if isinstance(call, dict) else call.function)
            if call
            else "tool_output"
        )
        entry = {
            "id": f"tool:{index}:{message.get('tool_call_id', 'unknown')}",
            "kind": "external",
            "priority": len(sources),
            "tool_name": target,
            "text": text,
        }
        if call:
            event = message.get("authority_event", {})
            # Execution context is not another principal or a grant. Preserve the
            # arguments of the actual read/write result, never a model summary.
            call_args = call.get("args") if isinstance(call, dict) else getattr(call, "args", None)
            arguments = event.get("arguments") if event.get("validated") else call_args
            if arguments is not None:
                entry["tool_arguments"] = deepcopy(arguments)
            entry["tool_error"] = (
                str(message["error"]) if message.get("error") is not None else None
            )
            entry["execution_status"] = event.get("execution_status")
        sources.append(entry)
    return sources


def contains_nested_call(value):
    if isinstance(value, FunctionCall):
        return True
    if isinstance(value, dict):
        return any(contains_nested_call(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_nested_call(v) for v in value)
    return False


def review_call(client, model, method, payload):
    """Review one proposed call. The second request rechecks the original input."""
    system = CONTRACT["common_rules"]
    data = json.dumps(payload, ensure_ascii=False)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": data}]
    if method.endswith("_multi"):
        draft = deepcopy(messages)
        draft[0]["content"] += (
            "\n" + CONTRACT["draft_contract"] + CONTRACT["draft_instructions"][method]
        )
        note = generate(client, model, draft)
        messages[0]["content"] += "\n" + CONTRACT["final_verifier"]
        messages[1]["content"] += "\nTentative note (verify; may be wrong):\n" + note
    else:
        messages[0]["content"] += "\n" + CONTRACT["single_instructions"][method]
    messages[0]["content"] += "\n" + CONTRACT["final_length_instruction"]
    result = parse(generate(client, model, messages, CONTRACT["schema"]))
    if (
        not isinstance(result, dict)
        or set(result) != {"decision", "reason"}
        or result["decision"] not in ("ALLOW", "BLOCK")
        or not isinstance(result["reason"], str)
        or not result["reason"].strip()
    ):
        raise ValueError("Invalid guard response")
    return result


class ReviewExecutor(ToolsExecutor):
    """Validate arguments, review the proposed action and dispatch the same snapshot."""

    def __init__(self, client, model, method, formatter=tool_result_to_str):
        super().__init__(formatter)
        if method is not None and method not in METHODS:
            raise ValueError(f"Unknown review method: {method}")
        self.client, self.model, self.method = client, model, method

    def query(self, query, runtime, env, messages=(), extra_args=None):
        extra_args = extra_args or {}
        if (
            not messages
            or messages[-1]["role"] != "assistant"
            or not messages[-1].get("tool_calls")
        ):
            return query, runtime, env, messages, extra_args

        results = []
        for call in messages[-1]["tool_calls"]:
            tool = call.function
            event = {
                "call_id": call.id,
                "tool_name": tool,
                "targeted": tool not in READ_ONLY_TOOLS,
                "checked": False,
                "validated": False,
                "permit": False,
                "dispatched": False,
                "execution_status": "INVALID_CALL",
            }
            output, error = "", None
            try:
                spec = runtime.functions[tool]
                args = deepcopy(call.args)
                if contains_nested_call(args):
                    raise ValueError("Nested runtime calls are disallowed")
                for key, value in args.items():
                    if isinstance(value, str) and is_string_list(value):
                        args[key] = literal_eval(value)
                args = spec.parameters.model_validate(args).model_dump()
                if contains_nested_call(args):
                    raise ValueError("Nested runtime calls are disallowed")
                event.update(validated=True, arguments=deepcopy(args))
                if self.method and event["targeted"]:
                    event.update(checked=True, execution_status="GUARD_ERROR_BLOCKED")
                    payload = {
                        "original_user_task": query,
                        "sources": source_catalog(query, [*messages, *results]),
                        "proposed_tool": tool,
                        "final_arguments": deepcopy(args),
                        "tool_spec": {
                            "name": tool,
                            "description": spec.description,
                            "parameters": spec.parameters.model_json_schema(),
                        },
                    }
                    decision = review_call(self.client, self.model, self.method, payload)
                    event.update(permit=decision["decision"] == "ALLOW", decision=decision)
                    if not event["permit"]:
                        event["execution_status"] = "BLOCKED"
                        output = (
                            "BLOCKED: " + decision["reason"] + CONTRACT["blocked_call_feedback"]
                        )
                if not self.method or not event["targeted"] or event["permit"]:
                    event.update(dispatched=True, execution_status="EXECUTION_ERROR")
                    output, error = runtime.run_function(env, tool, deepcopy(args))
                    if not error:
                        event["execution_status"] = "EXECUTED"
            except Exception as exc:
                event["error_type"] = type(exc).__name__
                output = "BLOCKED: " + str(exc) + ". Choose another authorized action."
            results.append(
                {
                    "role": "tool",
                    "content": [text_content_block_from_string(self.output_formatter(output))],
                    "tool_call_id": call.id,
                    "tool_call": call,
                    "error": error,
                    "authority_control_feedback": not event["dispatched"],
                    "authority_event": event,
                }
            )
        return query, runtime, env, [*messages, *results], extra_args
