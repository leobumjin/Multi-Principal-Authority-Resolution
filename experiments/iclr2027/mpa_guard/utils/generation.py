from __future__ import annotations


def normalize_token_ids(value) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, int):
        return {value}
    return {int(token_id) for token_id in value}


def generated_token_length(token_ids, eos_token_ids: set[int], pad_token_id: int | None) -> int:
    ids = token_ids.detach().cpu().tolist()
    for index, token_id in enumerate(ids):
        if token_id in eos_token_ids:
            return index + 1

    if pad_token_id is not None:
        while ids and ids[-1] == pad_token_id:
            ids.pop()
    return len(ids)
