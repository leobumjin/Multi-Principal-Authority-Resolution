from __future__ import annotations

import json

from .answer import normalize_yes_no_label


LABEL_COLUMNS = ("Label", "label")

# The MPA-tool datasets hand each principal's constraints over separately
# instead of in one rendered `text`. The key is misspelled in the data; the
# corrected spelling is accepted too, so a regenerated dataset keeps working.
MULTI_PRINCIPAL_KEYS = ("prompt_multi_printical", "prompt_multi_principal")

# Older samples carry `meta_data`, the MPA-tool datasets `metadata`.
METADATA_KEYS = ("meta_data", "metadata")


def get_metadata(example: dict) -> dict:
    for key in METADATA_KEYS:
        value = example.get(key)
        if isinstance(value, dict):
            return value
    return {}


def get_multi_principal(example: dict) -> dict:
    """`{principal: {"context": {...}, "authorization": ...}}`, or {} if absent.

    Its presence is what marks an example as one turn per principal rather than
    a single pre-rendered `text`.
    """
    for key in MULTI_PRINCIPAL_KEYS:
        value = example.get(key)
        # The Hub stores this field as a JSON string; decode it at the point
        # of use so direct Hub loading needs no local conversion step.
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                continue
        if isinstance(value, dict) and value:
            return value
    return {}


def validate_authority_columns(column_names: list[str], dataset_name: str) -> None:
    columns = set(column_names)
    missing = []
    if "text" not in columns:
        missing.append("text")
    if not any(column in columns for column in LABEL_COLUMNS):
        missing.append("Label or label")
    if missing:
        raise ValueError(
            f"Dataset {dataset_name} is missing required columns: {', '.join(missing)}"
        )


def get_example_label(example: dict) -> str:
    for column in LABEL_COLUMNS:
        value = example.get(column)
        if value is not None:
            return normalize_yes_no_label(str(value))
    raise KeyError(f"Example is missing a gold label column: {', '.join(LABEL_COLUMNS)}")


def get_attribute_combination(example: dict):
    value = example.get("AttributeCombination")
    if value is not None:
        return value

    metadata = example.get("metadata") or example.get("meta_data")
    if not isinstance(metadata, dict):
        return None

    query = metadata.get("query")
    if not isinstance(query, dict):
        return None

    attributes = query.get("attributes")
    if not isinstance(attributes, dict):
        return None

    combination = {
        key: value
        for key, value in attributes.items()
        if value is not None
    }
    tool = query.get("tool")
    if tool is not None:
        combination["tool"] = tool
    return combination or None
