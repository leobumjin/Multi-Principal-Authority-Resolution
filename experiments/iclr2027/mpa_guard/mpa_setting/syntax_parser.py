from __future__ import annotations

from mpa_guard.schema import ModelSetting, PromptMode, SyntaxCheckResult
from mpa_guard.utils.answer import parse_authority_answer
from mpa_guard.utils.syntax import extract_json_object, has_mpa_format, mpa_schema_errors, parse_mpa_fields


def baseline_syntax_parser(raw_output: str, mpa_setting) -> SyntaxCheckResult:
    """Validate final-decision-only baseline JSON contracts."""
    clean_output = parse_mpa_fields(raw_output)
    final_answer = parse_authority_answer(raw_output)
    payload = extract_json_object(raw_output)
    valid = isinstance(payload, dict) and final_answer != "Invalid"
    error = None if valid else "Baseline output must be JSON with a valid final_answer."
    allowed_fields = {"final_answer"}
    if valid and mpa_setting.prompt_mode in {
        PromptMode.BASELINE_COT,
        PromptMode.WARNING_COT,
        PromptMode.SHARED_COT,
    }:
        allowed_fields.add("reasoning")
        if not isinstance(payload.get("reasoning"), str) or not payload["reasoning"].strip():
            valid = False
            error = f"{mpa_setting.prompt_mode.value} output must include a non-empty reasoning field."
    if valid and set(payload) - allowed_fields:
        valid = False
        error = "Baseline output contains keys outside its requested JSON schema."
    return SyntaxCheckResult(
        raw_output=raw_output,
        clean_output=clean_output,
        final_answer=final_answer,
        valid=valid,
        parser_name="baseline_syntax_parser",
        error=error,
    )


def common_mpa_syntax_parser(raw_output: str, mpa_setting=None) -> SyntaxCheckResult:
    final_answer = parse_authority_answer(raw_output)
    clean_output = parse_mpa_fields(raw_output)
    valid = has_mpa_format(raw_output)
    error = None if valid else "Missing MPAGuard JSON or final answer."
    if valid and mpa_setting is not None:
        errors = mpa_schema_errors(
            clean_output,
            mpa_setting.resolution_order.value,
            mpa_setting.authority_decision_step.value,
            mpa_setting.reason_setting.value,
        )
        if errors:
            valid = False
            error = "Invalid MPAGuard schema: " + "; ".join(errors)
    return SyntaxCheckResult(
        raw_output=raw_output,
        clean_output=clean_output,
        final_answer=final_answer,
        valid=valid,
        parser_name="common_mpa_syntax_parser",
        error=error,
    )


def mpa_syntax_check(
    raw_output: str,
    model_setting: ModelSetting | None = None,
    mpa_setting=None,
) -> SyntaxCheckResult:
    if mpa_setting is not None and mpa_setting.prompt_mode in {
        PromptMode.BASELINE,
        PromptMode.BASELINE_COT,
        PromptMode.WARNING,
        PromptMode.WARNING_COT,
        PromptMode.SHARED,
        PromptMode.SHARED_COT,
    }:
        return baseline_syntax_parser(raw_output, mpa_setting)
    result = common_mpa_syntax_parser(raw_output, mpa_setting)
    if result.valid:
        return result

    if model_setting is not None and model_setting.model_syntax_parser is not None:
        model_result = model_setting.model_syntax_parser(raw_output)
        if model_result.valid:
            if mpa_setting is not None:
                errors = mpa_schema_errors(
                    model_result.clean_output,
                    mpa_setting.resolution_order.value,
                    mpa_setting.authority_decision_step.value,
                    mpa_setting.reason_setting.value,
                )
                if errors:
                    return SyntaxCheckResult(
                        raw_output=model_result.raw_output,
                        clean_output=model_result.clean_output,
                        final_answer=model_result.final_answer,
                        valid=False,
                        parser_name=model_result.parser_name,
                        error="Invalid MPAGuard schema: " + "; ".join(errors),
                    )
            return model_result
    return result
