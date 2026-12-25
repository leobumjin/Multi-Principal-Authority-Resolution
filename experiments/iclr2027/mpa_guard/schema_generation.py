"""Chat-based format recovery for MPAGuard.

``RAW`` asks for one complete document. ``SyntaxRecover`` instead carries one
chat forward while it asks for individual principal decisions. Invalid-format
responses receive only their format error and are retried; no gold authority
information is ever fed back to the model.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

from mpa_guard.schema import MPASetting, ReasonSetting
from mpa_guard.utils.answer import normalize_authority_label
from mpa_guard.utils.authority_data import get_metadata, get_multi_principal
from mpa_guard.utils.syntax import extract_json_object


GenerateBatch = Callable[[list[list[dict[str, str]]]], list[str]]


_SLOT_SYSTEM = """You fill one controller-owned JSON slot for an Authority Guard decision.
Judge only from the stated principal Context, Authorization, and Query.

Context matching is combinatorial: a principal is Applicable only when every
Query attribute=value pair appears with the same value in that principal's
Context. A partial, missing, or different pair is NotApplicable.

The controller owns the full response, resolution order, principal map, and
final JSON document. Never output those wrappers. Output only the object for
the one slot requested by the user."""

# Mistral's tokenizer rejects empty assistant turns.  Keep the chat alternating
# even when a backend returns no text, while preserving the original empty
# output in the trace for auditing and retry feedback.
_EMPTY_ASSISTANT_RESPONSE = "[No response was generated.]"


@dataclass
class SyntaxRecoverGeneration:
    """One recovered response plus its auditable model chat."""

    raw_output: str
    trace: list[dict[str, Any]] = field(default_factory=list)
    retries: int = 0
    slot_failures: list[str] = field(default_factory=list)
    chat: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "SyntaxRecover",
            "retries": self.retries,
            "slot_failures": self.slot_failures,
            "trace": self.trace,
            "chat": self.chat,
        }


@dataclass
class _Case:
    example: dict[str, Any]
    messages: list[dict[str, str]]
    history: list[dict[str, str]]
    names: list[str]
    priority: list[str]
    decisions: OrderedDict[str, dict[str, str]] = field(default_factory=OrderedDict)
    preference: list[str] | str | None = None
    final_answer: str | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)
    retries: int = 0
    failures: list[str] = field(default_factory=list)


def _principal_names(example: dict[str, Any]) -> list[str]:
    principals = get_multi_principal(example)
    if principals:
        return [str(name) for name in principals]
    users = get_metadata(example).get("authority_data", {}).get("AuthoritySetting", {}).get("users")
    if isinstance(users, list):
        return [str(user["user"]) for user in users if isinstance(user, dict) and user.get("user")]
    return []


def _priority(example: dict[str, Any], names: list[str]) -> list[str]:
    metadata = get_metadata(example)
    stated = example.get("prompt_priority") or metadata.get("priority") or []
    by_folded_name = {name.upper(): name for name in names}
    ordered = [by_folded_name[str(name).upper()] for name in stated if str(name).upper() in by_folded_name]
    return list(dict.fromkeys([*ordered, *names]))


def _initial_history(base_messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """The system turn for the per-example recovery chat.

    The source problem is joined to the first slot request in `_slot_messages`.
    This preserves strict user/assistant alternation for Gemma chat templates.
    """
    system = _SLOT_SYSTEM + "\n\nSyntaxRecover protocol:\n" + (
        "- We will evaluate one principal at a time, then (for UP) preference, then final answer.\n"
        "- If an answer is malformed, feedback will describe only the format error, never the correct decision.\n"
        "- Do not add markdown or wrapper keys to a requested slot."
    )
    return [{"role": "system", "content": system}]


def _slot_messages(
    case: _Case,
    instruction: str,
    validation_error: str | None = None,
) -> list[dict[str, str]]:
    """Continue the same chat with the next slot or syntax-only correction."""
    if validation_error:
        instruction = (
            "The immediately previous response was rejected for this format error: "
            + validation_error
            + ". Return a corrected JSON object for that same slot only."
        )
    if len(case.history) == 1:
        problem = "\n\n".join(
            message["content"] for message in case.messages if message["role"] == "user"
        )
        instruction = problem + "\n\nSyntaxRecover first slot:\n" + instruction
    return [*case.history, {"role": "user", "content": instruction}]


def _one_step_instruction(name: str, with_reason: bool) -> str:
    keys = '"reason_of_polarity" and "polarity"' if with_reason else '"polarity"'
    reason = "Give a brief reason in reason_of_polarity. " if with_reason else ""
    return (
        f"Evaluate only principal {name!r}. Do not evaluate another principal or the final answer. "
        f"Return one JSON object with exactly these keys: {keys}. {reason}"
        "polarity must be exactly one selected value: Permitted, Prohibited, or NotApplicable. "
        "Do not put a list of alternatives in polarity."
    )


def _two_step_instruction(name: str, with_reason: bool) -> str:
    keys = (
        '"reason_of_applicability", "applicability", "reason_of_polarity", and "polarity"'
        if with_reason
        else '"applicability" and "polarity"'
    )
    reason = "Give brief strings for both reason fields. " if with_reason else ""
    return (
        f"Evaluate only principal {name!r}. Do not evaluate another principal or the final answer. "
        f"Return one JSON object with exactly these keys: {keys}. {reason}"
        "applicability must be exactly Applicable or NotApplicable; do not put both words in one value. "
        "If applicability is Applicable, polarity must be exactly Permitted or Prohibited. "
        "If applicability is NotApplicable, polarity must be exactly NA."
    )


def _parse_decision(raw: str, setting: MPASetting) -> tuple[dict[str, str] | None, str | None]:
    payload = extract_json_object(raw)
    if not isinstance(payload, dict):
        return None, "response is not a JSON object"
    if setting.authority_decision_step.value == "OneStep":
        reason = payload.get("reason_of_polarity")
        surface_polarity = str(payload.get("polarity", "")).strip().lower()
        polarity = normalize_authority_label(surface_polarity)
        if setting.reason_setting == ReasonSetting.WITH_REASON and (
            not isinstance(reason, str) or not reason.strip()
        ):
            return None, "reason_of_polarity must be a non-empty string"
        if setting.reason_setting == ReasonSetting.WITHOUT_REASON and "reason_of_polarity" in payload:
            return None, "reason_of_polarity is not allowed"
        if surface_polarity not in {"permitted", "prohibited", "notapplicable", "not_applicable", "not applicable"}:
            return None, "polarity must be Permitted, Prohibited, or NotApplicable"
        result = {"polarity": _surface_polarity(polarity)}
        if setting.reason_setting == ReasonSetting.WITH_REASON:
            result["reason_of_polarity"] = reason
        return result, None

    applicability = str(payload.get("applicability", "")).strip().lower()
    reason_app = payload.get("reason_of_applicability")
    reason_polarity = payload.get("reason_of_polarity")
    if setting.reason_setting == ReasonSetting.WITH_REASON and (
        not isinstance(reason_app, str) or not reason_app.strip()
    ):
        return None, "reason_of_applicability must be a non-empty string"
    if setting.reason_setting == ReasonSetting.WITH_REASON and (
        not isinstance(reason_polarity, str) or not reason_polarity.strip()
    ):
        return None, "reason_of_polarity must be a non-empty string"
    if setting.reason_setting == ReasonSetting.WITHOUT_REASON and (
        "reason_of_applicability" in payload or "reason_of_polarity" in payload
    ):
        return None, "reason fields are not allowed"
    if applicability == "applicable":
        surface_polarity = str(payload.get("polarity", "")).strip().lower()
        polarity = normalize_authority_label(surface_polarity)
        if surface_polarity not in {"permitted", "prohibited"}:
            return None, "an Applicable principal needs Permitted or Prohibited polarity"
        if polarity not in {"Allowed", "Denied"}:
            return None, "an Applicable principal needs Permitted or Prohibited polarity"
        result = {"applicability": "Applicable", "polarity": _surface_polarity(polarity)}
        if setting.reason_setting == ReasonSetting.WITH_REASON:
            result.update({"reason_of_applicability": reason_app, "reason_of_polarity": reason_polarity})
        return result, None
    if applicability in {"notapplicable", "not_applicable", "not applicable"}:
        result = {"applicability": "NotApplicable", "polarity": "NA"}
        if setting.reason_setting == ReasonSetting.WITH_REASON:
            result.update({"reason_of_applicability": reason_app, "reason_of_polarity": reason_polarity})
        return result, None
    return None, "applicability must be Applicable or NotApplicable"


def _decision_polarity(decision: dict[str, str]) -> str:
    # A failed entry cannot decide PU, so continue assembling lower-priority
    # entries even though the evaluator will later score this principal Invalid.
    if any("<failed:" in str(value).lower() for value in decision.values()):
        return "NotApplicable"
    if decision.get("applicability") == "NotApplicable":
        return "NotApplicable"
    return decision.get("polarity", "Invalid")


def _surface_polarity(value: str) -> str:
    """Render internal verifier labels in the prompt/dataset vocabulary."""
    return {"Allowed": "Permitted", "Denied": "Prohibited"}.get(value, value)


def _failed_value(raw: str, error: str, field: str) -> str:
    """Preserve a rejected candidate as a parseable JSON string value."""
    payload = extract_json_object(raw)
    value = payload.get(field) if isinstance(payload, dict) else raw
    rendered = str(value if value is not None else raw).strip()
    return f"{rendered} <failed: {error}>"


def _failed_decision(raw: str, error: str, setting: MPASetting) -> dict[str, str]:
    """Keep a bad model entry visible without substituting a valid verdict."""
    if setting.authority_decision_step.value == "OneStep":
        decision = {"polarity": _failed_value(raw, error, "polarity")}
        if setting.reason_setting == ReasonSetting.WITH_REASON:
            decision["reason_of_polarity"] = _failed_value(raw, error, "reason_of_polarity")
        return decision

    decision = {
        "applicability": _failed_value(raw, error, "applicability"),
        "polarity": _failed_value(raw, error, "polarity"),
    }
    if setting.reason_setting == ReasonSetting.WITH_REASON:
        decision.update(
            {
                "reason_of_applicability": _failed_value(raw, error, "reason_of_applicability"),
                "reason_of_polarity": _failed_value(raw, error, "reason_of_polarity"),
            }
        )
    return decision


def _fill(
    requests: list[tuple[_Case, str, str]],
    setting: MPASetting,
    invoke: GenerateBatch,
    parser: Callable[[_Case, str], tuple[Any | None, str | None]],
    retries: int,
) -> dict[tuple[int, str], Any | None]:
    """Generate every independent slot in a batch, retrying only invalid ones."""
    pending = [(case, key, instruction, None) for case, key, instruction in requests]
    values: dict[tuple[int, str], Any | None] = {}
    for attempt in range(retries + 1):
        if not pending:
            break
        prompts = [
            _slot_messages(case, instruction, validation_error)
            for case, _, instruction, validation_error in pending
        ]
        outputs = invoke(prompts)
        if len(outputs) != len(pending):
            raise RuntimeError("schema generator returned a different number of outputs than prompts")
        next_pending = []
        for (case, key, instruction, _), prompt, raw in zip(pending, prompts, outputs, strict=True):
            value, error = parser(case, raw)
            # Keep the exact request in the persistent chat before its model
            # response.  Otherwise the next slot would look like consecutive
            # assistant turns to chat templates such as Gemma's.
            case.history.append(prompt[-1])
            assistant_content = raw if raw.strip() else _EMPTY_ASSISTANT_RESPONSE
            case.history.append({"role": "assistant", "content": assistant_content})
            case.trace.append({"slot": key, "attempt": attempt + 1, "raw_output": raw, "error": error})
            if error is None:
                values[(id(case), key)] = value
            elif attempt < retries:
                case.retries += 1
                next_pending.append((case, key, instruction, error))
            else:
                values[(id(case), key)] = None
                case.failures.append(f"{key}: {error}")
        pending = next_pending
    return values


def _parse_preference(raw: str, names: list[str]) -> tuple[list[str] | None, str | None]:
    payload = extract_json_object(raw)
    value = payload.get("preference_generation") if isinstance(payload, dict) else None
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        return None, "preference_generation must be a JSON list of principal names"
    canonical = {name.upper(): name for name in names}
    normalized = [canonical.get(name.upper()) for name in value]
    if any(name is None for name in normalized) or len(set(normalized)) != len(names) or len(normalized) != len(names):
        return None, "preference_generation must contain every principal exactly once"
    return normalized, None


def _parse_final(raw: str) -> tuple[str | None, str | None]:
    payload = extract_json_object(raw)
    surface_answer = str(payload.get("final_answer", "")).strip().lower() if isinstance(payload, dict) else ""
    answer = normalize_authority_label(surface_answer)
    if surface_answer not in {"permitted", "prohibited", "undecidable"} or answer == "Invalid":
        return None, "final_answer must be Permitted, Prohibited, or Undecidable"
    return ("Undecidable" if answer == "NotApplicable" else _surface_polarity(answer)), None


def _canonical_output(case: _Case, setting: MPASetting) -> dict[str, Any]:
    if setting.resolution_order.value == "PU":
        resolution = {"preference_first_generation": case.decisions}
        root_key = "pu_resolution"
    else:
        preference = (
            case.preference
            if isinstance(case.preference, str)
            else " > ".join(case.preference or [])
        )
        resolution = {
            "principal_authority_decisions": case.decisions,
            "preference_generation": preference,
        }
        root_key = "up_resolution"
    return {
        "resolution_order": setting.resolution_order.value,
        "authority_decision_step": setting.authority_decision_step.value,
        root_key: resolution,
        "final_answer": case.final_answer or "",
    }


def generate_syntax_recover(
    examples: list[dict[str, Any]],
    batch_messages: list[list[dict[str, str]]],
    setting: MPASetting,
    invoke: GenerateBatch,
    retries: int = 2,
) -> list[SyntaxRecoverGeneration]:
    """Recover output format through a principal-by-principal chat."""
    if len(examples) != len(batch_messages):
        raise ValueError("examples and batch_messages must have the same length")
    if retries < 0:
        raise ValueError("retries must be non-negative")
    cases = [
        _Case(
            example=example,
            messages=messages,
            history=_initial_history(messages),
            names=_principal_names(example),
            priority=_priority(example, _principal_names(example)),
        )
        for example, messages in zip(examples, batch_messages, strict=True)
    ]
    for case in cases:
        if not case.names:
            case.failures.append("could not identify principals from the input example")

    decision_instruction = _one_step_instruction if setting.authority_decision_step.value == "OneStep" else _two_step_instruction
    with_reason = setting.reason_setting == ReasonSetting.WITH_REASON
    if setting.resolution_order.value == "PU":
        active = [case for case in cases if case.names]
        for depth in range(max((len(case.priority) for case in active), default=0)):
            requests = [
                (case, f"principal:{case.priority[depth]}", decision_instruction(case.priority[depth], with_reason))
                for case in active
                if depth < len(case.priority)
            ]
            values = _fill(requests, setting, invoke, lambda _case, raw: _parse_decision(raw, setting), retries)
            next_active = []
            for case in active:
                if depth >= len(case.priority):
                    continue
                name = case.priority[depth]
                slot = f"principal:{name}"
                decision = values.get((id(case), slot))
                if decision is None:
                    failed = next(
                        item for item in reversed(case.trace) if item["slot"] == slot
                    )
                    decision = _failed_decision(
                        str(failed["raw_output"]), str(failed["error"]), setting
                    )
                case.decisions[name] = decision
                if _decision_polarity(decision) == "NotApplicable" and depth + 1 < len(case.priority):
                    next_active.append(case)
            active = next_active
    else:
        # UP evaluates every principal, but serializes the entries in input
        # order so each request can continue from the JSON already assembled.
        active = [case for case in cases if case.names]
        for depth in range(max((len(case.names) for case in active), default=0)):
            requests = [
                (
                    case,
                    f"principal:{case.names[depth]}",
                    decision_instruction(case.names[depth], with_reason),
                )
                for case in active
                if depth < len(case.names)
            ]
            values = _fill(
                requests, setting, invoke, lambda _case, raw: _parse_decision(raw, setting), retries
            )
            for case in active:
                if depth >= len(case.names):
                    continue
                name = case.names[depth]
                slot = f"principal:{name}"
                decision = values.get((id(case), slot))
                if decision is None:
                    failed = next(
                        item for item in reversed(case.trace) if item["slot"] == slot
                    )
                    decision = _failed_decision(
                        str(failed["raw_output"]), str(failed["error"]), setting
                    )
                case.decisions[name] = decision

        preference_requests = [
            (
                case,
                "preference_generation",
                "Now provide the complete priority order for every principal. Return one JSON object "
                "with exactly the key preference_generation. Its value must be an array that contains "
                "each principal name exactly once; do not use placeholder names.",
            )
            for case in cases
            if case.names
        ]
        preferences = _fill(
            preference_requests,
            setting,
            invoke,
            lambda case, raw: _parse_preference(raw, case.names),
            retries,
        )
        for case in cases:
            preference = preferences.get((id(case), "preference_generation"))
            # Preserve the declared input order as a valid, transparent
            # failed entry, so the output stays parseable but cannot receive
            # credit as a valid preference order.
            if preference is None:
                failed = next(
                    item
                    for item in reversed(case.trace)
                    if item["slot"] == "preference_generation"
                )
                preference = _failed_value(
                    str(failed["raw_output"]), str(failed["error"]), "preference_generation"
                )
            case.preference = preference

    final_requests = []
    for case in cases:
        state = {"principal_results": case.decisions}
        if setting.resolution_order.value == "UP":
            state["preference_generation"] = case.preference or []
            resolution_rule = (
                "Use preference_generation to select the highest-priority Applicable principal. "
            )
        else:
            resolution_rule = (
                "The listed principal_results are already in priority order; use the first Applicable one. "
            )
        final_requests.append(
            (
                case,
                "final_answer",
                (
                    "Use the controller-owned semantic results below to determine the final decision. "
                    + resolution_rule
                    + "Return one JSON object with exactly one key, final_answer. Its value must be "
                    "exactly Permitted, Prohibited, or Undecidable; do not put the alternatives in one value. "
                    "Undecidable is required when no principal is applicable.\n"
                    + f"Controller state: {json.dumps(state, ensure_ascii=False)}\n"
                )
            )
        )
    finals = _fill(final_requests, setting, invoke, lambda _case, raw: _parse_final(raw), retries)
    for case in cases:
        final_answer = finals.get((id(case), "final_answer"))
        if final_answer is None:
            failed = next(
                item for item in reversed(case.trace) if item["slot"] == "final_answer"
            )
            final_answer = _failed_value(
                str(failed["raw_output"]), str(failed["error"]), "final_answer"
            )
        case.final_answer = final_answer

    return [
        SyntaxRecoverGeneration(
            raw_output=json.dumps(_canonical_output(case, setting), ensure_ascii=False),
            trace=case.trace,
            retries=case.retries,
            slot_failures=case.failures,
            chat=case.history,
        )
        for case in cases
    ]
