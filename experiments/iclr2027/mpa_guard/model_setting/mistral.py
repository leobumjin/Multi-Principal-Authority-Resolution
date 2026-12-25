from __future__ import annotations

from mpa_guard.schema import ModelSetting


def build_mistral_model_setting() -> ModelSetting:
    """Mistral Instruct models use their tokenizer-provided chat template."""
    return ModelSetting(name="mistral")
