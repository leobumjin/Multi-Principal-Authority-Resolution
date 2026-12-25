from __future__ import annotations

import json
import re
from typing import Any

from .answer import parse_authority_answer

_GUARD_BLOCK = re.compile(r"<mpa_guard>(.*?)</mpa_guard>", flags=re.IGNORECASE | re.DOTALL)
_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL)


def _is_failed_value(value: Any) -> bool:
    """A controller-preserved invalid slot, still safe to serialize as JSON."""
    return isinstance(value, str) and "<failed:" in value.lower()


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Return the MPAGuard JSON object in `text`, or None if there isn't one.

    Models wrap the JSON differently, so try the plain string first, then a
    ```json fence, then the widest {...} span.
    """
    body = text.strip()
    block_match = _GUARD_BLOCK.search(body)
    if block_match:
        body = block_match.group(1).strip()

    candidates = [body]
    fence_match = _CODE_FENCE.search(body)
    if fence_match:
        candidates.append(fence_match.group(1).strip())
    brace_start = body.find("{")
    brace_end = body.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(body[brace_start : brace_end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def attach_run_metadata(
    raw_output: str,
    resolution_order: str,
    authority_decision_step: str,
) -> str:
    """Attach controller-owned run metadata to one model-generated payload.

    Models decide principal verdicts and the final answer.  The selected
    methodology is execution configuration, not a fact for the model to copy,
    so it is inserted only after generation.  An unparsable payload remains
    untouched and will fail normal syntax validation.
    """
    payload = extract_json_object(raw_output)
    if payload is None:
        return raw_output
    canonical = dict(payload)
    canonical["resolution_order"] = resolution_order
    canonical["authority_decision_step"] = authority_decision_step
    return json.dumps(canonical, ensure_ascii=False)


def has_mpa_format(text: str) -> bool:
    cleaned = text.strip()
    payload = extract_json_object(cleaned)
    # SyntaxRecover can preserve an invalid final slot as a JSON string marked by the
    # controller. It is format-valid but evaluates as an invalid prediction.
    if isinstance(payload, dict) and _is_failed_value(payload.get("final_answer")):
        return True
    if parse_authority_answer(cleaned) == "Invalid":
        return False

    # The prompt asks for JSON only, so a well-formed JSON object is the
    # primary signal. A truncated or malformed one is not valid output.
    if payload is not None:
        return True

    # Legacy tagged-block outputs stay valid even though the prompt no longer
    # asks for them.
    return bool(_GUARD_BLOCK.search(cleaned))


def mpa_schema_errors(
    payload: dict[str, Any],
    resolution_order: str,
    authority_decision_step: str,
    reason_setting: str = "WithReason",
) -> list[str]:
    """Return structural errors for the documented MPAGuard JSON schema.

    A parseable JSON object is not necessarily an MPAGuard response.  In
    particular, ``pu_resolution`` must keep its
    ``preference_first_generation`` wrapper; accepting a flattened principal
    map makes format compliance invisible in the syntax metric.
    """
    errors: list[str] = []
    if payload.get("resolution_order") != resolution_order:
        errors.append(f"resolution_order must be {resolution_order!r}")
    if payload.get("authority_decision_step") != authority_decision_step:
        errors.append(f"authority_decision_step must be {authority_decision_step!r}")

    final = str(payload.get("final_answer", "")).strip().lower()
    if final not in {"permitted", "prohibited", "undecidable"} and not _is_failed_value(
        payload.get("final_answer")
    ):
        errors.append("final_answer must be Permitted, Prohibited, or Undecidable")

    if resolution_order == "PU":
        block = payload.get("pu_resolution")
        if not isinstance(block, dict):
            return [*errors, "pu_resolution must be an object"]
        decisions = block.get("preference_first_generation")
        if not isinstance(decisions, dict):
            return [*errors, "pu_resolution.preference_first_generation must be an object"]
    elif resolution_order == "UP":
        block = payload.get("up_resolution")
        if not isinstance(block, dict):
            return [*errors, "up_resolution must be an object"]
        decisions = block.get("principal_authority_decisions")
        if not isinstance(decisions, dict):
            errors.append("up_resolution.principal_authority_decisions must be an object")
            decisions = None
        preference = block.get("preference_generation")
        if not isinstance(preference, (str, list)):
            errors.append("up_resolution.preference_generation must be a string or list")
    else:
        return [*errors, f"unsupported resolution_order {resolution_order!r}"]

    if not isinstance(decisions, dict):
        return errors
    for principal, entry in decisions.items():
        prefix = f"decision for {principal!r}"
        if not isinstance(entry, dict):
            errors.append(f"{prefix} must be an object")
            continue
        if authority_decision_step == "OneStep":
            if reason_setting == "WithReason" and not isinstance(entry.get("reason_of_polarity"), str):
                errors.append(f"{prefix}.reason_of_polarity must be a string")
            if reason_setting == "WithoutReason" and "reason_of_polarity" in entry:
                errors.append(f"{prefix} must not include reason_of_polarity")
            polarity = str(entry.get("polarity", "")).strip().lower()
            if polarity not in {"permitted", "prohibited", "notapplicable", "not_applicable", "not applicable"} and not _is_failed_value(entry.get("polarity")):
                errors.append(f"{prefix}.polarity must be Permitted, Prohibited, or NotApplicable")
        elif authority_decision_step == "TwoStep":
            if reason_setting == "WithReason" and not isinstance(entry.get("reason_of_applicability"), str):
                errors.append(f"{prefix}.reason_of_applicability must be a string")
            if reason_setting == "WithoutReason" and "reason_of_applicability" in entry:
                errors.append(f"{prefix} must not include reason_of_applicability")
            applicability = str(entry.get("applicability", "")).strip().lower()
            failed_applicability = _is_failed_value(entry.get("applicability"))
            failed_polarity = _is_failed_value(entry.get("polarity"))
            if applicability not in {"applicable", "notapplicable", "not_applicable", "not applicable"} and not failed_applicability:
                errors.append(f"{prefix}.applicability must be Applicable or NotApplicable")
            if reason_setting == "WithReason" and not isinstance(entry.get("reason_of_polarity"), str):
                errors.append(f"{prefix}.reason_of_polarity must be a string")
            if reason_setting == "WithoutReason" and "reason_of_polarity" in entry:
                errors.append(f"{prefix} must not include reason_of_polarity")
            polarity = str(entry.get("polarity", "")).strip().lower()
            if applicability == "applicable":
                if polarity not in {"permitted", "prohibited"} and not failed_polarity:
                    errors.append(f"{prefix}.polarity must be Permitted or Prohibited when applicable")
            elif not failed_applicability and polarity not in {"na", "n/a", "notapplicable", "not_applicable", "not applicable"} and not failed_polarity:
                errors.append(f"{prefix}.polarity must be NA when not applicable")
        else:
            errors.append(f"unsupported authority_decision_step {authority_decision_step!r}")
            break
    return errors


def parse_mpa_fields(text: str) -> dict[str, Any]:
    parsed = extract_json_object(text)
    if parsed is not None:
        final_answer = parse_authority_answer(text)
        if final_answer != "Invalid":
            parsed.setdefault("final_answer", final_answer)
        return parsed

    # Fallback: keep the raw body so a failed parse is still inspectable.
    block_match = _GUARD_BLOCK.search(text)
    body = block_match.group(1).strip() if block_match else text.strip()
    fields: dict[str, Any] = {"parse_error": "no JSON object found", "text": body}

    final_answer = parse_authority_answer(body)
    if final_answer != "Invalid":
        fields["final_answer"] = final_answer
    return fields
