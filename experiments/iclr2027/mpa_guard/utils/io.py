from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def sanitize_path_part(value: str) -> str:
    return value.replace("/", "__")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def batched_examples(dataset, batch_size: int):
    for start in range(0, len(dataset), batch_size):
        end = min(start + batch_size, len(dataset))
        yield [dataset[index] for index in range(start, end)]
