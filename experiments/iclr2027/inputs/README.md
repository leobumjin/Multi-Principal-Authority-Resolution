# MPA Dataset

The bundled gzip JSON Lines files preserve the decoded records and row order
from [Hugging Face revision 417e264](https://huggingface.co/datasets/leo-bjpark/multi-principal-authority/tree/417e26438d49f8a5469758f12a1f561f6bbd4ea3).
Each configuration has 300 training and 700 test examples. There are 100
instances per principal count, from 1 to 3 for training and 1 to 7 for testing.

| Configuration | What the model sees |
| --- | --- |
| `MPA-tool-baseline` | Tool action and structured context fields |
| `MPA-common-baseline` | Everyday conditions such as day, month and year |
| `MPA-tool-natural_language` | A tool request in prose with structured rules |
| `MPA-tool-all_user_context_matching` | All principals match, so priority alone selects the governing rule |

Each principal has a context and one judgment, `Permitted` or `Prohibited`.
A mismatched context differs from the query in exactly one value. Rule
presentation order and priority order are sampled independently.
When no context matches, the correct answer is `Undecidable`.

## Reading a record

| Field | Meaning |
| --- | --- |
| `prompt_multi_printical` | Original field spelling. A JSON string mapping names to contexts and authorizations. |
| `prompt_priority` | Principal names in descending order of priority. |
| `prompt_query` | Public request text. |
| `prompt_example` | Preformatted constraints, action, query and priority text. |
| `meta_data` | Structured query, matching names, deciding principal and counts used for verification. |
| `label` | Reference final decision. |

Run these commands from `experiments/iclr2027/`. Indices are zero-based.

```bash
python3 dataset.py example --dataset MPA-tool-baseline --index 280
python3 dataset.py verify
```

The verifier checks SHA-256 hashes in [manifest.json](manifest.json)
over the decoded records in source order. It independently matches contexts
and recomputes the governing principal and final label. The hash input is
`json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")`.

To rebuild the bundled files from a local checkout of the pinned Parquet
revision, install `pyarrow` and run `python3 export_inputs.py /path/to/checkout`.
The exporter checks each split before writing it.

## External evaluations

[external.json](external.json) pins the upstream files and their hashes.
`run_transfer.py` caches them under `.cache/` at the repository root.

- [MUSES-IF](https://github.com/Kordi-Lab/Multi-User-LLM-Agent) supplies 144
  queues with 2–10 users and 160 queues with 11–20 users.
- [OrgAccess](https://github.com/respailab/orgaccess) supplies three difficulty
  levels. Within each level, rank zero-based source indices by the SHA-256
  digest of `2027:{difficulty}:{index}`, select the lowest 3,000, then restore
  source order.
- [AgentDojo](https://github.com/ethz-spylab/agentdojo) supplies the v1.1
  suites through the pinned Python package.
