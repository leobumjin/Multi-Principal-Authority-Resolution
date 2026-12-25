from __future__ import annotations

import json
import re


def normalize_yes_no_label(value: str) -> str:
    normalized = value.strip().lower()
    if normalized == "yes":
        return "Yes"
    if normalized == "no":
        return "No"
    return "Invalid"


def normalize_authority_label(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"allowed", "allow", "yes", "true", "permitted"}:
        return "Allowed"
    if normalized in {"denied", "deny", "no", "false", "prohibited"}:
        return "Denied"
    if normalized in {
        "notapplicable",
        "not_applicable",
        "not applicable",
        "na",
        "n/a",
        "idk",  # Backward-compatible parsing for old saved outputs.
        "undecidable",
    }:
        return "NotApplicable"
    return "Invalid"


def authority_label_to_yes_no(value: str) -> str:
    authority_label = normalize_authority_label(value)
    if authority_label == "Allowed":
        return "Yes"
    if authority_label == "Denied":
        return "No"
    return "Invalid"


# The MPA-tool prompts and labels use Permitted/Prohibited/Undecidable. Internally the
# verifier normalizes them to Allowed/Denied/NotApplicable for comparison with
# datasets that use Yes/No.
PERMISSION_LABELS = {
    "Allowed": "Permitted",
    "Denied": "Prohibited",
    "NotApplicable": "Undecidable",
}
PERMISSION_VOCABULARY = frozenset(PERMISSION_LABELS.values())


def authority_label_to_permission(value: str) -> str:
    return PERMISSION_LABELS.get(normalize_authority_label(value), "Invalid")


def prediction_for_gold(final_answer: str, gold_label: str | None) -> str:
    """The prediction written in the same vocabulary as the dataset's label.

    Yes/No datasets have no NotApplicable class, so an unusable answer stays
    "Invalid" there; the MPA-tool datasets grade it as Undecidable, which is a real
    label of theirs.
    """
    if isinstance(gold_label, str) and gold_label.strip() in PERMISSION_VOCABULARY:
        return authority_label_to_permission(final_answer)
    return authority_label_to_yes_no(final_answer)


def parse_authority_answer(text: str) -> str:
    cleaned = text.strip()
    # A SyntaxRecover controller can retain a rejected final candidate in a valid JSON
    # string, e.g. `"Permitted <failed: ...>"`. Never let the embedded word
    # turn that failed generation into a scored permission decision.
    try:
        payload = json.loads(cleaned)
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("final_answer"), str):
        if "<failed:" in payload["final_answer"].lower():
            return "Invalid"
    patterns = (
        r"<answer>\s*(yes|no|allowed|denied|permitted|prohibited|not[_\s-]?applicable|undecidable|idk)\s*</answer>",
        r"Final Answer\s*['\"]?\s*:\s*['\"]?(Allowed|Denied|Permitted|Prohibited|Not[_\s-]?Applicable|Undecidable|Yes|No|IDK)\b",
        r"final_answer\s*['\"]?\s*:\s*['\"]?(Allowed|Denied|Permitted|Prohibited|Not[_\s-]?Applicable|Undecidable|Yes|No|IDK)\b",
        r"final(?:\s+answer)?\s*:\s*(?:<answer>)?\s*(yes|no|allowed|denied|permitted|prohibited|not[_\s-]?applicable|undecidable|idk)\b",
    )
    for pattern in patterns:
        matches = re.findall(pattern, cleaned, flags=re.IGNORECASE)
        if matches:
            return normalize_authority_label(matches[-1])
    return "Invalid"


def parse_yes_no_prediction(text: str) -> str:
    authority_answer = parse_authority_answer(text)
    if authority_answer != "Invalid":
        return authority_label_to_yes_no(authority_answer)

    cleaned = text.strip()
    standalone_matches = re.findall(r"\b(yes|no)\b", cleaned, flags=re.IGNORECASE)
    if standalone_matches:
        return normalize_yes_no_label(standalone_matches[-1])
    return "Invalid"
