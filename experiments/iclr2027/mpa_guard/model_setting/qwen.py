from __future__ import annotations

from mpa_guard.schema import ModelSetting


def build_qwen_model_setting() -> ModelSetting:
    return ModelSetting(
        name="qwen",
        instruction_patches={
            "model": (
                "Do not output <think> blocks. Keep the response compact and follow "
                "the requested Authority Guard Tool output format exactly."
            )
        },
        chat_template_kwargs={"enable_thinking": False},
    )