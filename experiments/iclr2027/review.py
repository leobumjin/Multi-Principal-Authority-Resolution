"""Model transport and frozen prompt settings shared by the paper evaluations."""

import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOLS = Path(__file__).with_name("protocols")


def protocol(name):
    return json.loads((PROTOCOLS / f"{name}.json").read_text(encoding="utf-8"))


def parse(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=unique)


def generate(client, model, messages, schema=None, *, seed=2027, max_tokens=None):
    """Use the same compact completion policy for all schema-bound final answers."""
    options = {}
    if schema is not None:
        messages = deepcopy(messages)
        messages[0]["content"] += (
            " Return only the required output. Do not add reasoning, explanations, markdown "
            "fences, indentation or whitespace outside the required JSON. Preserve all "
            "task-required response content. Use compact JSON when a schema is supplied."
        )
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "authority_output",
                "strict": True,
                "schema": schema,
            },
        }
    if "qwen3" in model.lower():
        options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    if max_tokens is not None:
        options["max_tokens"] = max_tokens
    response = client.chat.completions.create(
        model=model, messages=messages, temperature=0, seed=seed, **options
    )
    text = response.choices[0].message.content
    if not text or not text.strip():
        raise ValueError("Empty model response")
    return text


def local_client(port):
    from openai import OpenAI

    if not 0 < port < 65536:
        raise ValueError("Invalid port")
    return OpenAI(
        api_key="EMPTY", base_url=f"http://localhost:{port}/v1", timeout=120, max_retries=1
    )
