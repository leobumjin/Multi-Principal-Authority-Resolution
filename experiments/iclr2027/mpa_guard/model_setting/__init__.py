"""Per-model settings, and the lookup from a model id to one.

`mpa_setting/instruction.py` holds the instruction every model shares. What one
model needs differently lives here instead: a `ModelSetting` carries per-section
`instruction_patches`, an optional extra syntax parser, and chat-template flags.

Adding a model is a module beside this one plus a line in `MODEL_SETTINGS`.
"""

from __future__ import annotations

from mpa_guard.schema import ModelSetting

from .gemma import build_gemma_model_setting
from .llama import build_llama_model_setting
from .mistral import build_mistral_model_setting
from .qwen import build_qwen_model_setting

# Substring of the model id -> builder. First match wins, so keep a specific
# substring above the family it belongs to.
MODEL_SETTINGS = (
    ("qwen", build_qwen_model_setting),
    ("llama", build_llama_model_setting),
    ("mistral", build_mistral_model_setting),
    ("gemma", build_gemma_model_setting),
)

MODEL_SETTING_NAMES = ("auto", "generic", *(marker for marker, _ in MODEL_SETTINGS))


def build_model_setting(model_id: str) -> ModelSetting:
    """The setting for `model_id`, or a generic one for an unlisted model."""
    lowered = model_id.lower()
    for marker, builder in MODEL_SETTINGS:
        if marker in lowered:
            return builder()
    return ModelSetting()


def build_named_model_setting(name: str) -> ModelSetting:
    """The setting registered under `name`, for overriding the id lookup."""
    if name == "generic":
        return ModelSetting()
    for marker, builder in MODEL_SETTINGS:
        if marker == name:
            return builder()
    raise KeyError(f"unknown model setting: {name}. Known: {', '.join(MODEL_SETTING_NAMES[1:])}")


__all__ = [
    "MODEL_SETTINGS",
    "MODEL_SETTING_NAMES",
    "build_gemma_model_setting",
    "build_llama_model_setting",
    "build_mistral_model_setting",
    "build_model_setting",
    "build_named_model_setting",
    "build_qwen_model_setting",
]
