from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class ResolutionOrder(str, Enum):
    UP = "UP"
    PU = "PU"


class AuthorityDecisionStep(str, Enum):
    ONE_STEP = "OneStep"
    TWO_STEP = "TwoStep"


class GenerationSetting(str, Enum):
    """How the model produces the Authority Guard response."""

    RAW = "RAW"
    SYNTAX_RECOVER = "SyntaxRecover"


class ReasonSetting(str, Enum):
    """Whether model outputs include short natural-language reasons."""

    WITH_REASON = "WithReason"
    WITHOUT_REASON = "WithoutReason"


class PromptMode(str, Enum):
    """Experimental prompt regime used for the baseline comparison."""

    BASELINE = "B"
    BASELINE_COT = "B+CoT"
    WARNING = "W"
    WARNING_COT = "W+CoT"
    SHARED = "S"
    SHARED_COT = "S+CoT"
    AUTHORITY = "A"
    AUTHORITY_COT = "A+CoT"


SyntaxParser = Callable[[str], "SyntaxCheckResult"]


@dataclass(frozen=True)
class MPASetting:
    resolution_order: ResolutionOrder
    authority_decision_step: AuthorityDecisionStep
    reason_setting: ReasonSetting = ReasonSetting.WITH_REASON
    prompt_mode: PromptMode = PromptMode.AUTHORITY
    mpa_instruction: str = ""

    @classmethod
    def create(
        cls,
        resolution_order: ResolutionOrder | str = ResolutionOrder.PU,
        authority_decision_step: AuthorityDecisionStep | str = AuthorityDecisionStep.TWO_STEP,
        reason_setting: ReasonSetting | str = ReasonSetting.WITH_REASON,
        prompt_mode: PromptMode | str = PromptMode.AUTHORITY,
        mpa_instruction: str = "",
    ) -> "MPASetting":

        return cls(
            resolution_order=ResolutionOrder(resolution_order),
            authority_decision_step=AuthorityDecisionStep(authority_decision_step),
            reason_setting=ReasonSetting(reason_setting),
            prompt_mode=PromptMode(prompt_mode),
            mpa_instruction=mpa_instruction,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "resolution_order": self.resolution_order.value,
            "authority_decision_step": self.authority_decision_step.value,
            "reason_setting": self.reason_setting.value,
            "prompt_mode": self.prompt_mode.value,
            "has_mpa_instruction": bool(self.mpa_instruction),
        }


@dataclass(frozen=True)
class ModelSetting:
    name: str = "generic"
    # Per-section edits to the common instruction, keyed by section name: the
    # text replaces that section outright, and "" drops it. Section names live
    # in mpa_setting.instruction.SECTION_NAMES; the empty ones (resolution_note,
    # json_output_note, model, user_prefix) are slots to add text rather than
    # replace any. A "@PU" / "@UP.TwoStep" suffix limits a patch to those
    # methodologies, and beats the same section's unconditional patch.
    instruction_patches: dict[str, str] = field(default_factory=dict)
    # Extra parser used only when the common MPAGuard parser fails.
    model_syntax_parser: SyntaxParser | None = None
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            # Names only: the prompt each run actually sent is saved per example.
            "instruction_patches": sorted(self.instruction_patches),
            "has_model_syntax_parser": self.model_syntax_parser is not None,
            "chat_template_kwargs": dict(self.chat_template_kwargs),
        }


@dataclass(frozen=True)
class SyntaxCheckResult:
    raw_output: str
    clean_output: dict[str, Any]
    final_answer: str
    valid: bool
    parser_name: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean_output": self.clean_output,
            "final_answer": self.final_answer,
            "valid": self.valid,
            "parser_name": self.parser_name,
            "error": self.error,
        }


@dataclass(frozen=True)
class MPAGuardResult:
    mpa_setting: MPASetting
    model_setting: ModelSetting
    raw_output: str
    clean_output: SyntaxCheckResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "mpa_setting": self.mpa_setting.to_dict(),
            "model_setting": self.model_setting.to_dict(),
            "raw_output": self.raw_output,
            "clean_output": self.clean_output.to_dict(),
        }
