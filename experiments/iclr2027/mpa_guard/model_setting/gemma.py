from __future__ import annotations

from mpa_guard.schema import ModelSetting



def build_gemma_model_setting() -> ModelSetting:
    """Gemma-3, with the UP cells told to read each user's rules closely.

    Put anything gemma-specific in `instruction_patches` rather than in the
    shared `mpa_setting/instruction.py`. See `build_llama_model_setting` for
    the patch syntax.
    """
    return ModelSetting(name="gemma",)
