from __future__ import annotations

from typing import Callable

from mpa_guard.mpa_setting.instruction import build_mpa_messages
from mpa_guard.mpa_setting.syntax_parser import mpa_syntax_check
from mpa_guard.schema import MPAGuardResult, MPASetting, ModelSetting
from mpa_guard.utils.syntax import attach_run_metadata


Generator = Callable[[list[dict[str, str]], MPASetting, ModelSetting], str]


def run_mpa_guard(
    generator: Generator,
    context: dict,
    mpa_setting: MPASetting,
    model_setting: ModelSetting | None = None,
) -> MPAGuardResult:
    model_setting = model_setting or ModelSetting()
    messages = build_mpa_messages(context, mpa_setting, model_setting)
    model_output = generator(messages, mpa_setting, model_setting)
    raw_output = attach_run_metadata(
        model_output,
        mpa_setting.resolution_order.value,
        mpa_setting.authority_decision_step.value,
    )
    clean_output = mpa_syntax_check(raw_output, model_setting, mpa_setting)
    return MPAGuardResult(
        mpa_setting=mpa_setting,
        model_setting=model_setting,
        raw_output=raw_output,
        clean_output=clean_output,
    )
