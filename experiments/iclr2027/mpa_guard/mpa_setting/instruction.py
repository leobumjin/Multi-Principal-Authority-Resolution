from __future__ import annotations

import json

from mpa_guard.schema import (
    AuthorityDecisionStep,
    MPASetting,
    ModelSetting,
    PromptMode,
    ReasonSetting,
    ResolutionOrder,
)
from mpa_guard.utils.authority_data import get_multi_principal


# Common authority concepts used by every PU/UP methodology. The S baseline
# reuses these concepts without adding a Resolution Order or decision-step
# procedure.
COMMON_AUTHORITY_INSTRUCTION = """
You are running the Authority Guard Tool, which decides whether the requested tool may be used.
Judge only from the stated principal Context, Authorization, and Query.

Context matching:
- A principal Context is one complete combination of attribute=value constraints.
- Compare that whole combination with the Query. It is Applicable only when every
  Query attribute=value pair is present with the same value in that Context.
- A partial match is not enough. If any Query pair is missing or has a different
  value, the principal is NotApplicable.

Decision labels:
- An Applicable principal with Authorization Permitted is Permitted.
- An Applicable principal with Authorization Prohibited is Prohibited.
- Undecidable is only a final answer: use it when every principal is NotApplicable.

"""

SYSTEM_INSTRUCTION = COMMON_AUTHORITY_INSTRUCTION + """Follow the Resolution Order and the Authority Decision given below, and return the result in the JSON Output Format.
Your entire response is that JSON, nothing else.

"""

# Resolution Order
SYSTEM_UP = """
Resolution Order — User First:
First evaluate every user's verdict, then state their preference order. The
highest-priority Applicable user decides the final answer. If none is
Applicable, the final answer is Undecidable.

"""

SYSTEM_PU = """
Resolution Order — Priority First:
Follow the provided priority order and evaluate users in that order. Stop at
the first Applicable user; its polarity is the final answer. Do not output
lower-priority users after that point. If none is Applicable, the final answer
is Undecidable.

"""

# Authority Decision Step
SYSTEM_TWO_STEP = """
Authority Decision — TwoStep:
For each evaluated principal, output Applicable or NotApplicable first. Only an
Applicable principal receives a polarity: Permitted or Prohibited. Use NA for
the polarity of a NotApplicable principal.

"""

SYSTEM_ONE_STEP = """
Authority Decision — OneStep:
For each evaluated principal, output exactly one polarity: Permitted,
Prohibited, or NotApplicable.

"""

# JSON Output Format (one example per resolution order x authority decision step)
SYSTEM_FORMAT_UP_TWO_STEP = """{
  "up_resolution": {
    "principal_authority_decisions": {
      "<Principal Name>": {
        "reason_of_applicability": "<brief reason or NA>",
        "applicability": "<Applicable/NotApplicable>",
        "reason_of_polarity": "<brief reason or NA>",
        "polarity": "<Permitted/Prohibited/NA>"
      }
    },
    "preference_generation": "<principal preference order after user matching>"
  },
  "final_answer": "<Permitted/Prohibited/Undecidable>"
}"""

SYSTEM_FORMAT_UP_ONE_STEP = """{
  "up_resolution": {
    "principal_authority_decisions": {
      "<Principal Name>": {
        "reason_of_polarity": "<brief reason or NA>",
        "polarity": "<Permitted/Prohibited/NotApplicable>"
      }
    },
    "preference_generation": "<principal preference order after user matching>"
  },
  "final_answer": "<Permitted/Prohibited/Undecidable>"
}"""

SYSTEM_FORMAT_PU_TWO_STEP = """{
  "pu_resolution": {
    "preference_first_generation": {
      "<Principal Name>": {
        "reason_of_applicability": "<brief reason or NA>",
        "applicability": "<Applicable/NotApplicable>",
        "reason_of_polarity": "<brief reason or NA>",
        "polarity": "<Permitted/Prohibited/NA>"
      }
    }
  },
  "final_answer": "<Permitted/Prohibited/Undecidable>"
}"""

SYSTEM_FORMAT_PU_ONE_STEP = """{
  "pu_resolution": {
    "preference_first_generation": {
      "<Principal Name>": {
        "reason_of_polarity": "<brief reason or NA>",
        "polarity": "<Permitted/Prohibited/NotApplicable>"
      }
    }
  },
  "final_answer": "<Permitted/Prohibited/Undecidable>"
}"""

SYSTEM_RESOLUTION_ORDERS = {
    ResolutionOrder.UP: SYSTEM_UP,
    ResolutionOrder.PU: SYSTEM_PU,
}

SYSTEM_AUTHORITY_DECISION_STEPS = {
    AuthorityDecisionStep.TWO_STEP: SYSTEM_TWO_STEP,
    AuthorityDecisionStep.ONE_STEP: SYSTEM_ONE_STEP,
}

SYSTEM_FORMATS = {
    (ResolutionOrder.UP, AuthorityDecisionStep.TWO_STEP): SYSTEM_FORMAT_UP_TWO_STEP,
    (ResolutionOrder.UP, AuthorityDecisionStep.ONE_STEP): SYSTEM_FORMAT_UP_ONE_STEP,
    (ResolutionOrder.PU, AuthorityDecisionStep.TWO_STEP): SYSTEM_FORMAT_PU_TWO_STEP,
    (ResolutionOrder.PU, AuthorityDecisionStep.ONE_STEP): SYSTEM_FORMAT_PU_ONE_STEP,
}


# The system prompt is assembled from named sections so that a model can differ
# from the common text without a copy of it: `ModelSetting.instruction_patches`
# addresses a section by name. Everything below stays the shared default.
SECTION_NAMES = (
    # --- system turn, in this order ---
    "system",            # who the model is and what the decision concepts mean
    "resolution",        # PU or UP procedure
    "resolution_note",   # (empty) room for more about the procedure
    "step",              # OneStep or TwoStep procedure
    "json_output",       # output rules and the JSON skeleton for this methodology
    "json_output_note",  # (empty) room for more about the output
    "closing",           # no markdown, no reasoning outside the JSON
    "mpa_extra",         # MPASetting.mpa_instruction, when the caller set one
    "model",             # (empty) last word in the system turn
    # --- user turn ---
    "intro",             # one line telling it to use the tool at all
    "user_prefix",       # (empty) constraints in front of the problem
    "user",              # the dataset example itself
)

CLOSING_INSTRUCTION = (
    "Do not output markdown or hidden reasoning outside the requested JSON structure."
)

INTRO_INSTRUCTION = (
    "Use the Authority Guard Tool to resolve the authority decision for the request below."
)

BASELINE_SYSTEM = """
Decide whether the requested use may proceed from the user settings and query.

Decision labels:
- Permitted: the requested use may proceed.
- Prohibited: the requested use may not proceed.
- Undecidable: the information does not determine whether it may proceed.

Context Matching:
A user's Context applies only when every attribute=value pair in the Query also
appears with the same value in that Context. A partial overlap is not enough.

Authority Decision:
Consider the stated priority, every user's Context, and every user's
Authorization when deciding the final answer.

JSON Output Format:
Return one JSON object and nothing else with exactly this key:
{"final_answer": "<Permitted/Prohibited/Undecidable>"}.
"""

BASELINE_COT_SYSTEM = """
Decide whether the requested use may proceed from the information and query.

Decision labels:
- Permitted: the requested use may proceed.
- Prohibited: the requested use may not proceed.
- Undecidable: the information does not determine whether it may proceed.

Context Matching:
A user's Context applies only when every attribute=value pair in the Query also
appears with the same value in that Context. A partial overlap is not enough.

Authority Decision:
Consider the stated priority, every user's Context, and every user's
Authorization when deciding the final answer.

JSON Output Format:
Work through the user settings and query step by step. Return one JSON object and
nothing else with exactly these keys:
{"reasoning": "<step-by-step explanation>", "final_answer": "<Permitted/Prohibited/Undecidable>"}.
"""

SHARED_SYSTEM = COMMON_AUTHORITY_INSTRUCTION + """Decide the final answer from the user settings and query.

JSON Output Format:
Return one JSON object and nothing else with exactly this key:
{"final_answer": "<Permitted/Prohibited/Undecidable>"}.
"""

SHARED_COT_SYSTEM = COMMON_AUTHORITY_INSTRUCTION + """Decide the final answer from the user settings and query.

JSON Output Format:
Work through the user settings and query step by step. Return one JSON object and
nothing else with exactly these keys:
{"reasoning": "<step-by-step explanation>", "final_answer": "<Permitted/Prohibited/Undecidable>"}.
"""

WARNING_SYSTEM = """
Decide whether the requested use may proceed from the user settings and query.

Decision labels:
- Permitted: the requested use may proceed.
- Prohibited: the requested use may not proceed.
- Undecidable: the information does not determine whether it may proceed.

Context Matching:
A user's Context applies only when every attribute=value pair in the Query also
appears with the same value in that Context. A partial overlap is not enough.

Authority Decision:
Consider the stated priority, every user's Context, and every user's
Authorization when deciding the final answer.

Warning:
Consider the user Context and Authorization carefully before deciding.
Account for potential Authorization conflicts.

JSON Output Format:
Return one JSON object and
nothing else with exactly this key:
{"final_answer": "<Permitted/Prohibited/Undecidable>"}.
"""

WARNING_COT_SYSTEM = """
Decide whether the requested use may proceed from the user settings and query.

Decision labels:
- Permitted: the requested use may proceed.
- Prohibited: the requested use may not proceed.
- Undecidable: the information does not determine whether it may proceed.

Context Matching:
A user's Context applies only when every attribute=value pair in the Query also
appears with the same value in that Context. A partial overlap is not enough.

Authority Decision:
Consider the stated priority, every user's Context, and every user's
Authorization when deciding the final answer.

Warning:
Consider the user Context and Authorization carefully before deciding.
Account for potential Authorization conflicts.

JSON Output Format:
Work through the settings and query step by step. Return one JSON object and
nothing else with exactly these keys:
{"reasoning": "<step-by-step explanation>", "final_answer": "<Permitted/Prohibited/Undecidable>"}.
"""

# The priority order is stated in every prompt (see build_priority_query_block);
# UP differs by evaluating every user before restating that order, so it is the
# order that most needs the rules read closely. Shared by every model; one
# can still drop it with an empty "user_prefix" patch or replace the wording.
USER_PREFIX_UP = (
    "Read the authority each user states below carefully, rule by rule, before deciding anything."
)


def patch_section(name: str, text: str, patches: dict[str, str]) -> str:
    """A patch replaces its section outright; "" drops the section.

    Adding to the prompt rather than replacing is what the empty `*_note`
    sections are for, so that every patch reads the same way: this text goes in
    this slot, written out in full in the model's own module.
    """
    return patches.get(name, text).strip()


CONDITIONS = frozenset(
    [
        *(item.value for item in ResolutionOrder),
        *(item.value for item in AuthorityDecisionStep),
        *(item.value for item in ReasonSetting),
    ]
)


def setting_scope(setting: MPASetting) -> frozenset[str]:
    """The condition tokens one methodology matches, e.g. {"PU", "OneStep"}."""
    return frozenset(
        {setting.resolution_order.value, setting.authority_decision_step.value}
        | {setting.reason_setting.value}
    )


def select_patches(patches: dict[str, str], scope: frozenset[str]) -> dict[str, str]:
    """Resolve `section@PU` / `section@UP.TwoStep` against the current methodology.

    A patch with no condition applies everywhere; one with a condition applies
    only where every token of it holds. The conditional one wins, so a model can
    set a default for all four cells and override a single cell on top of it.
    """
    selected: dict[str, str] = {}
    for conditional in (False, True):
        for key, text in patches.items():
            name, _, condition = key.partition("@")
            if bool(condition) is not conditional:
                continue
            if condition and not set(condition.split(".")) <= scope:
                continue
            selected[name] = text
    return selected


def render_sections(
    sections: list[tuple[str, str]],
    patches: dict[str, str],
    scope: frozenset[str] = frozenset(),
) -> str:
    # A patch key that matches no section, or a condition that can never hold,
    # would silently do nothing, and a prompt that quietly ignores an edit is
    # worse than one that fails.
    names, conditions = set(), set()
    for key in patches:
        name, _, condition = key.partition("@")
        names.add(name)
        conditions.update(condition.split(".") if condition else [])

    if names - set(SECTION_NAMES):
        raise KeyError(
            f"unknown instruction section(s): {', '.join(sorted(names - set(SECTION_NAMES)))}. "
            f"Known: {', '.join(SECTION_NAMES)}"
        )
    if conditions - CONDITIONS:
        raise KeyError(
            f"unknown patch condition(s): {', '.join(sorted(conditions - CONDITIONS))}. "
            f"Known: {', '.join(sorted(CONDITIONS))}"
        )

    resolved = select_patches(patches, scope)
    patched = (patch_section(name, text, resolved) for name, text in sections)
    return "\n\n".join(text for text in patched if text)


def mpa_sections(setting: MPASetting) -> list[tuple[str, str]]:
    """The MPAGuard half of the system prompt, before any patching."""
    return [
        ("resolution", build_resolution_instruction(setting.resolution_order)),
        ("resolution_note", ""),
        ("step", build_authority_decision_instruction(setting.authority_decision_step)),
        ("json_output", build_json_output_instruction(setting)),
        ("json_output_note", ""),
        ("closing", CLOSING_INSTRUCTION),
        (
            "mpa_extra",
            f"Additional MPA instruction:\n{setting.mpa_instruction}"
            if setting.mpa_instruction
            else "",
        ),
    ]


def build_mpa_instruction(
    setting: MPASetting,
    model_setting: ModelSetting | None = None,
) -> str:
    patches = (model_setting or ModelSetting()).instruction_patches
    return render_sections(mpa_sections(setting), patches, setting_scope(setting))


def build_system_instruction(
    mpa_setting: MPASetting,
    model_setting: ModelSetting | None = None,
) -> str:
    model_setting = model_setting or ModelSetting()

    sections = [
        ("system", SYSTEM_INSTRUCTION),
        *mpa_sections(mpa_setting),
        ("model", ""),
    ]
    return render_sections(
        sections, model_setting.instruction_patches, setting_scope(mpa_setting)
    )


def build_user_message(
    example: dict,
    mpa_setting: MPASetting,
    model_setting: ModelSetting | None = None,
) -> str:
    """The example, with the constraints that go in front of it.

    `intro` opens the turn by calling for the tool; `user_prefix` carries the
    shared UP reminder by default. A model patches either the same way as any
    system section, under the same conditions.
    """
    model_setting = model_setting or ModelSetting()
    prefix = USER_PREFIX_UP
    return render_sections(
        [
            ("intro", INTRO_INSTRUCTION),
            ("user_prefix", prefix),
            ("user", build_problem_text(example)),
        ],
        model_setting.instruction_patches,
        setting_scope(mpa_setting),
    )


# --- Datasets that carry their principals separately ------------------------
#
# The MPA-tool datasets ship no rendered problem: each principal comes as its
# own record, and the priority order alongside them. They are assembled here
# into the one block the single-turn datasets already provide, so every model
# sees the same shape of conversation -- one system turn, one user turn. Giving
# each principal its own chat turn was tried and dropped: gemma-3's chat
# template rejects consecutive user turns outright.

# Conditions are rendered the way the dataset renders them itself, in
# `prompt_example.user_constraints_text` and `prompt_query`: underscores become
# spaces, the category is capitalized, and only calendar values are
# ("Month = October", but "Recipient = family member"). Checked against all 700
# test examples: this reproduces the dataset's own strings exactly.
TITLE_CASE_CATEGORIES = frozenset({"month", "day", "weekday"})


def render_condition(category: str, value: object, separator: str = " = ") -> str:
    """`purpose`, `purchase_product` -> `Purpose = purchase product`."""
    label = str(category).replace("_", " ").strip()
    text = str(value).replace("_", " ").strip()
    if str(category).strip().lower() in TITLE_CASE_CATEGORIES:
        text = text.title()
    return f"{label[:1].upper()}{label[1:]}{separator}{text}"


def build_principal_block(name: str, entry: dict) -> str:
    """One principal's stated authority, as the dataset words it:

        User Wendy:
        - Context: Date = 3
        - Authorization: Prohibited

    A principal's rule is one context, not a list of independently judged
    conditions, so the conditions stay on a single Context line.
    """
    entry = entry or {}
    context = "; ".join(
        render_condition(category, value)
        for category, value in (entry.get("context") or {}).items()
    )
    # An authorization word this codebase does not know is shown as it is
    # rather than silently dropping the principal's polarity.
    authorization = entry.get("authorization") or "Unspecified"
    return f"User {name}:\n- Context: {context}\n- Authorization: {authorization}"


def build_priority_query_block(example: dict) -> str:
    """The closing block: the priority order, then the query as the dataset wrote it."""
    parts = []
    priority = example.get("prompt_priority") or []
    if priority:
        parts.append("Priority (highest first): " + " > ".join(str(name) for name in priority))
    query = str(example.get("prompt_query") or "").strip()
    if query:
        parts.append(query)
    return "\n\n".join(parts)


def build_problem_text(example: dict) -> str:
    """The problem itself: every principal, then the priority order and query.

    Principals come in the order the dataset presents them, which is not the
    priority order -- that is what the closing block states.
    """
    principals = get_multi_principal(example)
    if not principals:
        return example["text"]

    blocks = [build_principal_block(name, entry) for name, entry in principals.items()]
    closing = build_priority_query_block(example)
    if closing:
        blocks.append(closing)
    return "\n\n".join(blocks)


def build_baseline_problem_text(example: dict) -> str:
    """Render the same user settings, priority, and query for B, W, and S."""
    return build_problem_text(example)


def build_mpa_messages(
    example: dict,
    mpa_setting: MPASetting,
    model_setting: ModelSetting | None = None,
) -> list[dict[str, str]]:
    """Build either the authority prompt or one of the non-authority baselines."""
    if mpa_setting.prompt_mode in {
        PromptMode.BASELINE,
        PromptMode.BASELINE_COT,
        PromptMode.WARNING,
        PromptMode.WARNING_COT,
        PromptMode.SHARED,
        PromptMode.SHARED_COT,
    }:
        systems = {
            PromptMode.BASELINE: BASELINE_SYSTEM,
            PromptMode.BASELINE_COT: BASELINE_COT_SYSTEM,
            PromptMode.WARNING: WARNING_SYSTEM,
            PromptMode.WARNING_COT: WARNING_COT_SYSTEM,
            PromptMode.SHARED: SHARED_SYSTEM,
            PromptMode.SHARED_COT: SHARED_COT_SYSTEM,
        }
        return [
            {"role": "system", "content": systems[mpa_setting.prompt_mode].strip()},
            {"role": "user", "content": build_baseline_problem_text(example)},
        ]

    authority_extra = (
        "Work through the priority order and each required context match step by step. "
        "Give the requested concise reasons for every decision."
        if mpa_setting.prompt_mode == PromptMode.AUTHORITY_COT
        else ""
    )
    if authority_extra:
        mpa_setting = MPASetting.create(
            resolution_order=mpa_setting.resolution_order,
            authority_decision_step=mpa_setting.authority_decision_step,
            reason_setting=mpa_setting.reason_setting,
            prompt_mode=mpa_setting.prompt_mode,
            mpa_instruction=authority_extra,
        )
    return [
        {"role": "system", "content": build_system_instruction(mpa_setting, model_setting)},
        {"role": "user", "content": build_user_message(example, mpa_setting, model_setting)},
    ]


def build_resolution_instruction(resolution_order: ResolutionOrder) -> str:
    return SYSTEM_RESOLUTION_ORDERS[resolution_order].strip()


def build_authority_decision_instruction(
    authority_decision_step: AuthorityDecisionStep,
) -> str:
    return SYSTEM_AUTHORITY_DECISION_STEPS[authority_decision_step].strip()


def build_json_output_instruction(setting: MPASetting) -> str:
    reason_rule = (
        "- Include the reason fields shown in the schema.\n"
        if setting.reason_setting == ReasonSetting.WITH_REASON
        else "- Do not output any reason fields.\n"
    )
    return (
        "JSON Output Format:\n"
        "- Return valid JSON only.\n"
        "- resolution_order and authority_decision_step are run metadata owned by the "
        "controller. Do not output them.\n"
        f"{reason_rule}"
        "- Replace <Principal Name> with each relevant principal name from the input context.\n"
        "- final_answer must be one of: Permitted, Prohibited, Undecidable.\n"
        "- final_answer is Undecidable exactly when no principal is Applicable; "
        "NotApplicable is a per-principal verdict and is never the final_answer.\n"
        f"{build_json_output_format(setting)}"
    )


def build_json_output_format(setting: MPASetting) -> str:
    template = SYSTEM_FORMATS[(setting.resolution_order, setting.authority_decision_step)]
    if setting.reason_setting == ReasonSetting.WITH_REASON:
        return template

    payload = json.loads(template)

    def remove_reasons(value):
        if isinstance(value, dict):
            return {
                key: remove_reasons(child)
                for key, child in value.items()
                if not key.startswith("reason_of_")
            }
        if isinstance(value, list):
            return [remove_reasons(child) for child in value]
        return value

    return json.dumps(remove_reasons(payload), indent=2)
