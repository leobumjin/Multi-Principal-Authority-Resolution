"""Run MPAGuard on the bundled paper data. Use --dry-run to inspect prompts."""

# Adapted from the MPAGuard runner for the frozen MPA inputs and paper settings.
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset import CONFIGS, MANIFEST, load_rows
from mpa_guard import (
    AuthorityDecisionStep,
    GenerationSetting,
    ModelSetting,
    MPASetting,
    PromptMode,
    ReasonSetting,
    ResolutionOrder,
    build_mpa_messages,
)
from mpa_guard.backends import generate, split_model_spec
from mpa_guard.model_setting import (
    MODEL_SETTING_NAMES,
    build_model_setting,
    build_named_model_setting,
)
from mpa_guard.mpa_setting import mpa_syntax_check
from mpa_guard.schema_generation import generate_syntax_recover
from mpa_guard.utils import (
    get_metadata,
    prediction_for_gold,
    summarize,
    verify_example,
)
from mpa_guard.utils.syntax import attach_run_metadata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"
DEFAULT_DATASET_REPO = MANIFEST["repo"]


def enum_list(enum_cls):
    """Parse a comma-separated flag into enum members, keeping the given order."""

    def parse(value: str) -> list:
        items = []
        for part in value.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                item = enum_cls(part)
            except ValueError:
                valid = ", ".join(member.value for member in enum_cls)
                raise argparse.ArgumentTypeError(
                    f"invalid choice: {part!r} (choose from {valid})"
                ) from None
            if item not in items:
                items.append(item)
        if not items:
            raise argparse.ArgumentTypeError("expected at least one value")
        return items

    return parse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MPAGuard over a dataset with one model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        required=True,
        help=(
            "Model spec. Prefix with openai:/api:, anthropic:, gemini:, local: "
            "(HF transformers) or vllm: (same weights, vLLM engine). "
            "An unprefixed id is treated as local:."
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=CONFIGS,
        default=CONFIGS[0],
        help="Bundled dataset configuration.",
    )
    parser.add_argument("--dataset-split", choices=["train", "test"], default="test")
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Run all ten methods in Tables 7–10, overriding prompt, order, step, reason and generation flags.",
    )
    parser.add_argument(
        "--resolution-order",
        type=enum_list(ResolutionOrder),
        default=[ResolutionOrder.PU],
        help=(
            "PU walks the given priority order; UP judges every user first. "
            "One value, or a comma-separated list to sweep them in one process."
        ),
    )
    parser.add_argument(
        "--authority-decision-step",
        type=enum_list(AuthorityDecisionStep),
        default=[AuthorityDecisionStep.TWO_STEP],
        help=(
            "TwoStep asks applicability before polarity; OneStep asks once. "
            "One value, or a comma-separated list to sweep them in one process."
        ),
    )
    parser.add_argument(
        "--generation-setting",
        type=enum_list(GenerationSetting),
        default=[GenerationSetting.RAW],
        help=(
            "RAW lets the model emit the full document. SyntaxRecover asks for individual "
            "decision slots in a chat and retries invalid-format responses. One value, or a "
            "comma-separated list to sweep both."
        ),
    )
    parser.add_argument(
        "--reason-setting",
        type=enum_list(ReasonSetting),
        default=[ReasonSetting.WITHOUT_REASON],
        help="Include brief reasons, or emit verdicts only. One value or a comma-separated sweep.",
    )
    parser.add_argument(
        "--prompt-mode",
        type=enum_list(PromptMode),
        default=[PromptMode.AUTHORITY],
        help=(
            "B/B+CoT are label-only baselines; W/W+CoT add matching/conflict warnings; "
            "S/S+CoT use shared Authority Guard concepts without a resolution procedure; "
            "A/A+CoT use the priority-and-context authority procedure."
        ),
    )
    parser.add_argument(
        "--model-setting",
        choices=MODEL_SETTING_NAMES,
        default="auto",
        help="Which per-model instruction patches to apply. auto picks by --model.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument(
        "--syntax-recover-max-new-tokens",
        type=int,
        default=512,
        help="SyntaxRecover: per-slot response cap; the full-document cap remains --max-new-tokens.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--syntax-recover-retries",
        "--fail-recover-retries",
        "--schema-retries",
        dest="syntax_recover_retries",
        type=int,
        default=2,
        help="SyntaxRecover: retries after an invalid-format slot response.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Examples per generate() call. local: only; vllm: schedules the run itself.",
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N examples.",
    )
    subset.add_argument(
        "--index",
        type=int,
        default=None,
        help="Run only this one example, by position in the Hub split.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Leave an existing result file unchanged and run only missing settings.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=16384,
        help="vllm: only. Prompt+output ceiling.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="vllm: only. Fraction of the GPU the engine may claim.",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help=(
            "vllm: only. Split the model across this many GPUs, which a model "
            "whose weights do not fit on one card needs. Must equal the number "
            "of GPUs exposed through CUDA_VISIBLE_DEVICES."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "This (dataset, model) cell's directory. Each methodology writes "
            "its own subdirectory under it "
            "(default: outputs/<dataset>/<split>/<backend>/<model>/<selection>)."
        ),
    )
    parser.add_argument("--no-save", action="store_true", help="Write no results file.")
    parser.add_argument(
        "--print-prompt",
        action="store_true",
        help="Print the built messages before generating.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the prompts and stop, without loading a model.",
    )
    return parser.parse_args()


def load_examples(dataset: str, split: str, limit: int | None, index: int | None):
    indexed = list(enumerate(load_rows(dataset, split)))
    if limit is not None and limit <= 0:
        raise SystemExit("--limit must be positive")

    if index is not None:
        if not 0 <= index < len(indexed):
            raise SystemExit(
                f"--index {index} is out of range: {dataset}/{split} has {len(indexed)} examples."
            )
        return [indexed[index]]
    if limit is not None:
        return indexed[:limit]
    return indexed


def sanitize(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value)


def result_path(
    output_dir: Path, mpa_setting: MPASetting, generation_setting: GenerationSetting
) -> Path:
    """Keep baseline and structured prompts in distinct directories."""
    return (
        output_dir
        / f"prompt_{mpa_setting.prompt_mode.value}"
        / f"order_{mpa_setting.resolution_order.value}"
        / f"step_{mpa_setting.authority_decision_step.value}"
        / f"reason_{mpa_setting.reason_setting.value}"
        / f"generation_{generation_setting.value}"
        / "results.json"
    )


def describe_model_setting(model_setting: ModelSetting) -> str:
    """`"gemma (json_output+)"` -- which patches this run's prompt carried."""
    patches = ", ".join(sorted(model_setting.instruction_patches))
    return f"{model_setting.name} ({patches})" if patches else model_setting.name


def print_summary(total: int, invalid: int, correct: int, graded: int, verification: dict) -> None:
    print()
    print(f"{'syntax_valid':20s} {total - invalid}/{total}")
    if graded:
        print(f"{'accuracy':20s} {correct}/{graded} ({correct / graded:.1%})")
    if not verification.get("graded"):
        return
    # Report the chain separately from final-answer accuracy.
    sound = verification["chain_sound"]
    print(f"{'chain_sound':20s} {sound['count']}/{sound['of']} ({sound['rate']:.1%})")
    print(f"{'lucky_hits':20s} {verification['lucky_hits']} (right answer, unsound chain)")
    print(f"{'unlucky_misses':20s} {verification['unlucky_misses']} (sound chain, wrong answer)")


def run_setting(
    indexed_examples: list[tuple[int, dict]],
    backend: str,
    model_id: str,
    mpa_setting: MPASetting,
    generation_setting: GenerationSetting,
    model_setting: ModelSetting,
    args: argparse.Namespace,
) -> int:
    """Run every example under one methodology. Returns the invalid-output count."""
    output = result_path(args.output_dir, mpa_setting, generation_setting)
    if args.skip_existing and output.is_file() and not args.dry_run:
        print(f"=== MPAGuard === SKIP (exists)\nresults_file         {output}")
        return 0

    dataset_source = f"{DEFAULT_DATASET_REPO}/{args.dataset}/{args.dataset_split}"
    print("=== MPAGuard ===")
    for key, value in (
        ("backend", backend),
        ("model_id", model_id),
        ("dataset", dataset_source),
        ("examples", len(indexed_examples)),
        ("resolution_order", mpa_setting.resolution_order.value),
        ("authority_decision_step", mpa_setting.authority_decision_step.value),
        ("reason_setting", mpa_setting.reason_setting.value),
        ("prompt_mode", mpa_setting.prompt_mode.value),
        ("generation_setting", generation_setting.value),
        ("model_setting", describe_model_setting(model_setting)),
    ):
        print(f"{key:24s} {value}")
    print()

    invalid_count = 0
    correct_count = 0
    graded_count = 0
    rows = []
    verifications = []
    finals_correct = []

    # vLLM schedules continuously, so handing it the whole run beats chunking it.
    batch_size = len(indexed_examples) if backend == "vllm" else max(1, args.batch_size)

    for start in range(0, len(indexed_examples), batch_size):
        chunk = indexed_examples[start : start + batch_size]
        batch_messages = [
            build_mpa_messages(example, mpa_setting, model_setting) for _, example in chunk
        ]

        if args.print_prompt or args.dry_run:
            for messages in batch_messages:
                print("=== Prompt Messages ===")
                print(json.dumps(messages, indent=2, ensure_ascii=False))
        if args.dry_run:
            continue

        def invoke(prompts):
            return generate(
                backend,
                model_id,
                prompts,
                max_new_tokens=(
                    min(args.max_new_tokens, args.syntax_recover_max_new_tokens)
                    if generation_setting == GenerationSetting.SYNTAX_RECOVER
                    else args.max_new_tokens
                ),
                temperature=args.temperature,
                chat_template_kwargs=model_setting.chat_template_kwargs,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                tensor_parallel_size=args.tensor_parallel_size,
            )

        syntax_recover_outputs = None
        model_outputs = None
        if generation_setting == GenerationSetting.SYNTAX_RECOVER:
            syntax_recover_outputs = generate_syntax_recover(
                [example for _, example in chunk],
                batch_messages,
                mpa_setting,
                invoke,
                retries=args.syntax_recover_retries,
            )
            raw_outputs = [output.raw_output for output in syntax_recover_outputs]
        else:
            model_outputs = invoke(batch_messages)
            raw_outputs = [
                attach_run_metadata(
                    output,
                    mpa_setting.resolution_order.value,
                    mpa_setting.authority_decision_step.value,
                )
                if mpa_setting.prompt_mode in (PromptMode.AUTHORITY, PromptMode.AUTHORITY_COT)
                else output
                for output in model_outputs
            ]

        for (position, example), messages, raw_output, syntax_recover_output, model_output in zip(
            chunk,
            batch_messages,
            raw_outputs,
            syntax_recover_outputs or [None] * len(chunk),
            model_outputs or [None] * len(chunk),
            strict=True,
        ):
            syntax_result = mpa_syntax_check(raw_output, model_setting, mpa_setting)
            gold_label = example.get("label")
            # The model always answers in MPAGuard's own vocabulary; this puts
            # the answer in whichever vocabulary the dataset labels with.
            eval_label = prediction_for_gold(syntax_result.final_answer, gold_label)
            correct = None if gold_label is None else eval_label == gold_label

            if not syntax_result.valid:
                invalid_count += 1
            if correct is not None:
                graded_count += 1
                correct_count += int(correct)

            verification = verify_example(
                example,
                syntax_result.clean_output,
                syntax_result.final_answer,
                mpa_setting.resolution_order.value,
            )
            verifications.append(verification)
            finals_correct.append(correct)

            mark = "?" if correct is None else ("O" if correct else "X")
            print(
                f"  [{position:>3}] {mark}  valid={str(syntax_result.valid):5s} "
                f"pred={eval_label:10s} gold={gold_label or '-'}"
            )

            meta_data = get_metadata(example)
            rows.append(
                {
                    "input_index": position,
                    "dataset_index": position,
                    "num_users": example.get("num_users") or meta_data.get("user_count"),
                    "meta_data": meta_data or None,
                    "system_prompt": next(
                        (m["content"] for m in messages if m["role"] == "system"), ""
                    ),
                    # Joined so a reader sees the whole problem; the turn split
                    # itself is kept beside it when there is more than one.
                    "user_prompt": "\n\n".join(
                        m["content"] for m in messages if m["role"] == "user"
                    ),
                    "user_turns": (
                        [m["content"] for m in messages if m["role"] == "user"]
                        if sum(m["role"] == "user" for m in messages) > 1
                        else None
                    ),
                    "raw_output": raw_output,
                    "generation": (
                        syntax_recover_output.to_dict()
                        if syntax_recover_output is not None
                        else {"mode": "RAW", "model_output": model_output}
                    ),
                    "clean_output": syntax_result.to_dict(),
                    "final_answer": syntax_result.final_answer,
                    # Named for the label vocabulary it is compared against,
                    # which is Yes/No only for the GeneralAuthority datasets.
                    "eval_label": eval_label,
                    "gold_label": gold_label,
                    "correct": correct,
                    "syntax_valid": syntax_result.valid,
                    "syntax_error": syntax_result.error,
                    "verification": verification.to_dict(),
                }
            )

    if args.dry_run:
        print(f"dry run: {len(indexed_examples)} prompt(s) built, nothing generated")
        return 0

    verification_summary = summarize(verifications, finals_correct)
    print_summary(
        len(indexed_examples), invalid_count, correct_count, graded_count, verification_summary
    )

    if not args.no_save:
        payload = {
            "run": {
                "backend": backend,
                "model_id": model_id,
                "dataset": dataset_source,
                "dataset_repo": DEFAULT_DATASET_REPO,
                "dataset_revision": MANIFEST["revision"],
                "dataset_config": args.dataset,
                "dataset_split": args.dataset_split,
                "resolution_order": mpa_setting.resolution_order.value,
                "authority_decision_step": mpa_setting.authority_decision_step.value,
                "reason_setting": mpa_setting.reason_setting.value,
                "prompt_mode": mpa_setting.prompt_mode.value,
                "generation_setting": generation_setting.value,
                "syntax_recover_retries": (
                    args.syntax_recover_retries
                    if generation_setting == GenerationSetting.SYNTAX_RECOVER
                    else None
                ),
                "model_setting": model_setting.to_dict(),
                "examples": len(indexed_examples),
                "batch_size": batch_size,
                "max_new_tokens": args.max_new_tokens,
                "syntax_recover_max_new_tokens": (
                    min(args.max_new_tokens, args.syntax_recover_max_new_tokens)
                    if generation_setting == GenerationSetting.SYNTAX_RECOVER
                    else None
                ),
                "temperature": args.temperature,
                "syntax_valid": len(indexed_examples) - invalid_count,
                "correct": correct_count if graded_count else None,
                "graded": graded_count or None,
                "accuracy": (correct_count / graded_count) if graded_count else None,
                "verification": verification_summary,
            },
            "results": rows,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print()
        print(f"{'results_file':20s} {output}")

    return invalid_count


def paper_settings():
    baselines = [
        MPASetting.create(prompt_mode=mode, reason_setting="WithoutReason")
        for mode in ("B", "B+CoT", "W", "W+CoT", "S", "S+CoT")
    ]
    structured = [
        MPASetting.create(order, step, reason_setting="WithoutReason")
        for order in ("PU", "UP")
        for step in ("OneStep", "TwoStep")
    ]
    return baselines + structured


def main() -> None:
    args = parse_args()
    if args.paper:
        args.generation_setting = [GenerationSetting.RAW]
    baseline_modes = {
        PromptMode.BASELINE,
        PromptMode.BASELINE_COT,
        PromptMode.WARNING,
        PromptMode.WARNING_COT,
        PromptMode.SHARED,
        PromptMode.SHARED_COT,
    }
    if baseline_modes.intersection(args.prompt_mode) and (
        GenerationSetting.SYNTAX_RECOVER in args.generation_setting
    ):
        raise SystemExit(
            "SyntaxRecover is only defined for the authority JSON schema; "
            "use --generation-setting RAW for B/B+CoT/W/W+CoT/S/S+CoT."
        )
    backend, model_id = split_model_spec(args.model)
    model_setting = (
        build_model_setting(model_id)
        if args.model_setting == "auto"
        else build_named_model_setting(args.model_setting)
    )
    if args.output_dir is None:
        selection = "all" if args.limit is None else f"first_{args.limit}"
        if args.index is not None:
            selection = f"index_{args.index}"
        args.output_dir = (
            DEFAULT_OUTPUT_ROOT
            / args.dataset
            / args.dataset_split
            / backend
            / sanitize(model_id)
            / selection
        )
    indexed_examples = load_examples(args.dataset, args.dataset_split, args.limit, args.index)

    settings = (
        paper_settings()
        if args.paper
        else [
            MPASetting.create(
                resolution_order=resolution_order,
                authority_decision_step=authority_decision_step,
                reason_setting=reason_setting,
                prompt_mode=prompt_mode,
            )
            for prompt_mode in args.prompt_mode
            for resolution_order in args.resolution_order
            for authority_decision_step in args.authority_decision_step
            for reason_setting in args.reason_setting
        ]
    )

    run_settings = [
        (mpa_setting, generation_setting)
        for generation_setting in args.generation_setting
        for mpa_setting in settings
    ]
    invalid_total = 0
    for index, (mpa_setting, generation_setting) in enumerate(run_settings):
        if index:
            print()
        invalid_total += run_setting(
            indexed_examples,
            backend,
            model_id,
            mpa_setting,
            generation_setting,
            model_setting,
            args,
        )

    # 3 means the model broke the output format somewhere, which a caller
    # sweeping runs wants to notice without the run counting as lost.
    if invalid_total:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
