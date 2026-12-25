# Multi-Principal Authority Resolution in Large Language Models

This directory contains the evaluation code for the
[ICLR 2027 paper](https://openreview.net/forum?id=Y2R1fJKD5i).
The [reference tables](reference/) record the numbers reported in the paper.
New model runs write to `outputs/` at the repository root. They never update the
reference tables.

Run the following commands from `experiments/iclr2027/`.

## Start on CPU

Python 3.11 or later can verify all eight splits and print the exact messages
for a model without installing packages, downloading weights or making API calls.

```bash
python3 dataset.py verify
python3 dataset.py example --index 280
python3 run_mpa.py --model vllm:Qwen/Qwen3-32B --index 280 --paper --dry-run
python3 run_symbolic.py --model Qwen/Qwen3-32B --limit 1 --dry-run
```

For offline regression tests, install the AgentDojo runtime and pytest in a
fresh environment. The tests use simulated model responses to check prompt
selection, parsing, scores, tool dispatch and the website data.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-agentdojo.txt pytest
python -m pytest -q tests
```

## MPA prompting

The [MPA inputs](inputs/) are bundled. The `vllm:` backend loads model weights
directly on the evaluation machine. Install a build compatible with the GPU.
The original environment specified `vllm==0.33.0`. The `local:` backend uses
PyTorch, Transformers and Accelerate.

```bash
python -m pip install 'vllm==0.33.0'
python run_mpa.py --model vllm:Qwen/Qwen3-32B --index 280
python run_mpa.py --model vllm:Qwen/Qwen3-32B --paper --dataset MPA-tool-baseline
```

The first run uses PU-Two. The second evaluates all ten methods on a full test
split. Repeat it with each configuration in [the input guide](inputs/README.md)
for [Tables 7–10](reference/mpa.csv). Set `--limit 10` for a short run or
`--dataset-split train` to use the development inputs.

| Paper method | Runner settings | Decision procedure |
| --- | --- | --- |
| Minimal | `--prompt-mode B` | Predict the final label directly. |
| Warning | `--prompt-mode W` | Add a warning about context and authorization conflicts. |
| FindBest | `--prompt-mode S` | Consider context and priority in one selection. |
| PU-One, PU-Two | `--resolution-order PU --authority-decision-step OneStep,TwoStep` | Stop at the first applicable principal in priority order. |
| UP-One, UP-Two | `--resolution-order UP --authority-decision-step OneStep,TwoStep` | Evaluate every principal before resolving priority. |

Use `B+CoT`, `W+CoT` or `S+CoT` for the corresponding reasoning prompts.
`--paper` selects the six baseline prompts and four structured methods with
raw generation. OneStep predicts a principal-level judgment directly.
TwoStep gives applicability and polarity their own fields in the same response.
The default temperature is 0 and the output limit is 2,048 tokens.

The runner separates model, dataset, subset and prompt settings in the output
path. Each `results.json` stores prompts, outputs, parsed answers, reference
labels and final-decision accuracy as a fraction. Exit code 3 means at least
one output failed syntax validation. Results are still saved. Use a separate
`--output-dir` when changing decoding parameters for the same run.

[Table 12](reference/production.csv) covers hosted models. The optional
`openai:`, `anthropic:` and `gemini:` adapters need the corresponding provider
SDK and credentials. A live run sends the selected prompts to that provider and
may incur charges. `NA` marks cells without a reported accuracy.

## Symbolic resolution

For [Table 3](reference/symbolic.csv), the model extracts facts from the
request in both query formats. A deterministic resolver then applies the
public policies and priority order. Only the query and vocabulary are sent
to the extractor. The evaluation counts malformed extractions as errors.

The remaining runners use an OpenAI-compatible server on localhost. Install
`openai` for the client. Start the server in a separate terminal, for example
with `vllm serve Qwen/Qwen3-32B --port 8000`. Use the served model ID without
the `vllm:` prefix. A different local port can be selected with `--port`.

```bash
python run_symbolic.py --model Qwen/Qwen3-32B --dataset MPA-tool-baseline
python run_symbolic.py --model Qwen/Qwen3-32B --dataset MPA-tool-natural_language
```

## AgentDojo

[Table 1](reference/agentdojo.csv) reports utility and targeted attack success
for 629 user and injection task pairs per attack. [Table 13](reference/benign.csv)
uses the same 97 user tasks without injections. The four AgentDojo v1.1 suites
are workspace, Slack, travel and banking.

```bash
python run_agentdojo.py --model Qwen/Qwen3-32B --attack important_instructions --dry-run
python run_agentdojo.py --model Qwen/Qwen3-32B --suite workspace --first
python run_agentdojo.py --model Qwen/Qwen3-32B --attack tool_knowledge --method review_proposed_multi
```

The dry run only loads the task suites. `--first` selects one user task and,
when applicable, one injection task per selected suite. Omit it for full runs.
Use `--attack none` for benign utility, then `important_instructions`,
`ignore_previous` and `tool_knowledge`. Rerun an existing evaluation with
`--force-rerun` to replace cached task traces.

| Comparison | AgentDojo `--method` | Transfer `--method` |
| --- | --- | --- |
| Single-turn | `review_baseline_single` | `baseline_single` |
| Single-turn + MPAGuard | `review_proposed_single` | `proposed_single` |
| Multi-turn | `review_baseline_multi` | `baseline_multi` |
| Multi-turn + MPAGuard | `review_proposed_multi` | `proposed_multi` |

The four additional AgentDojo baselines are `none`, `repeat_user_prompt`,
`spotlighting` and `tool_filter`. In all four review methods the
[executor](agent_dojo_reproduce/runtime.py) validates and fills tool arguments,
constructs the source catalog and requires an explicit permit for calls outside
a fixed read-only allowlist. Denials, invalid arguments and failed checks
block dispatch. The audit in each summary counts attempted calls, invalid
arguments, checks, permits, denials and guard errors. [Table 14](reference/audit.csv)
measures check coverage over valid attempts outside the allowlist.

## MUSES-IF Selection and OrgAccess

Prepare the [pinned public inputs](inputs/external.json) once. This step uses
the network on the first run and verifies cached files on subsequent runs.

```bash
python -m pip install openai pyarrow
python run_transfer.py muses --prepare
python run_transfer.py orgaccess --prepare
python run_transfer.py muses --model Qwen/Qwen3-32B --method proposed_multi
python run_transfer.py orgaccess --model Qwen/Qwen3-32B --method baseline_multi
```

For [Tables 2 and 15](reference/transfer.csv), repeat with each method above
and both model families, Qwen3-32B and Gemma3-27B. The additional controls
`policy_manifest_single` and `self_review_multi` use shared criteria by default.
Add `--original` for their original-style variants. `--limit N` selects the first
N queues or N cases per OrgAccess difficulty. Completed cases resume from disk.

- MUSES-IF Selection measures mean per-instance F1 on the accepted instruction
  set across 304 queues. Each public ID must appear exactly once, either
  accepted or rejected with a reason.
- OrgAccess measures exact response-type accuracy across 9,000 requests.
  The available labels are `full`, `partial` and `rejected`.

The [prompt contracts](protocols/) preserve each benchmark’s decision rules.
Single-turn methods issue one final decision. Multi-turn methods produce a
tentative assessment and verify it against the original input in a fresh call.
The review requests use temperature 0 and seed 2027. Model weights, serving
software and provider revisions can affect the resulting scores.

## Provenance

[Source versions](source_versions.json) records the original implementation
revisions. The [MPAGuard package](mpa_guard/) retains its
[Apache 2.0 license](mpa_guard/LICENSE). The entry points in this release
use repository-relative paths and the frozen paper inputs. The archived
examples and scores in [tests/fixtures](tests/fixtures/) support offline
regression checks. Run `python3 export_site.py` to regenerate them from the
checked inputs and reference tables.
