"""Where the text actually comes from: one `generate()` over five backends.

A model is named by a spec string -- `openai:gpt-4.1-mini`, `local:Qwen/...`,
`vllm:Qwen/...` -- which `split_model_spec` turns into (backend, model id).
Everything above this module works in messages and never learns which backend
answered.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from mpa_guard.utils import generated_token_length, normalize_token_ids


# Blackwell's FlashAttention path currently asserts for Gemma/Mistral's
# head_dim=256 during vLLM warm-up. vLLM 0.27+ no longer honors the old
# VLLM_ATTENTION_BACKEND environment variable, so pass this setting directly
# to LLM below. An explicit caller selection still wins.
os.environ.setdefault("MPAGUARD_ATTENTION_BACKEND", "TRITON_ATTN")


def split_model_spec(model_id: str) -> tuple[str, str]:
    if model_id.startswith("openai:"):
        return "openai", model_id.removeprefix("openai:")
    if model_id.startswith("api:"):
        return "openai", model_id.removeprefix("api:")
    if model_id.startswith("anthropic:"):
        return "anthropic", model_id.removeprefix("anthropic:")
    if model_id.startswith("claude:"):
        return "anthropic", model_id.removeprefix("claude:")
    if model_id.startswith("gemini:"):
        return "gemini", model_id.removeprefix("gemini:")
    if model_id.startswith("local:"):
        return "local", model_id.removeprefix("local:")
    if model_id.startswith("vllm:"):
        return "vllm", model_id.removeprefix("vllm:")
    if model_id.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai", model_id
    return "local", model_id


def generate_openai(
    model_id: str,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is required for openai:/api: models.") from exc

    client = OpenAI()
    response = client.chat.completions.create(
        model=model_id,
        messages=messages,
        max_tokens=max_new_tokens,
        temperature=temperature,
    )
    content = response.choices[0].message.content
    return content or ""


def generate_anthropic(
    model_id: str,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
) -> str:
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError("The anthropic package is required for anthropic: models.") from exc

    system_prompt = "\n".join(
        message["content"] for message in messages if message["role"] == "system"
    )
    user_messages = [
        {"role": message["role"], "content": message["content"]}
        for message in messages
        if message["role"] != "system"
    ]
    client = anthropic.Anthropic()
    response = client.messages.create(
        model=model_id,
        system=system_prompt or None,
        messages=user_messages,
        max_tokens=max_new_tokens,
        temperature=temperature,
    )
    return "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )


def messages_to_prompt(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(
        f"{message['role'].upper()}:\n{message['content']}" for message in messages
    )


def generate_gemini(
    model_id: str,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
) -> str:
    prompt = messages_to_prompt(messages)
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        genai = None
        types = None

    if genai is not None and types is not None:
        client = genai.Client()
        response = client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=max_new_tokens,
                temperature=temperature,
            ),
        )
        return response.text or ""

    try:
        import google.generativeai as generativeai
    except ImportError as exc:
        raise RuntimeError(
            "The google-genai or google-generativeai package is required for gemini: models."
        ) from exc

    model = generativeai.GenerativeModel(model_id)
    response = model.generate_content(
        prompt,
        generation_config={
            "max_output_tokens": max_new_tokens,
            "temperature": temperature,
        },
    )
    return response.text or ""


def chat_prompts(tokenizer, batch_messages, chat_template_kwargs) -> list[str]:
    template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
        **(chat_template_kwargs or {}),
    }
    return [
        tokenizer.apply_chat_template(messages, **template_kwargs)
        for messages in batch_messages
    ]


@lru_cache(maxsize=1)
def load_local_model(model_id: str):
    """Load tokenizer/model once so repeated examples reuse the same weights."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype="auto",
        device_map="auto",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Decoder-only models must pad on the left so every sequence in a batch
    # ends at the generation point.
    tokenizer.padding_side = "left"
    if model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    eos_token_ids = normalize_token_ids(model.generation_config.eos_token_id)
    if tokenizer.eos_token_id is not None:
        eos_token_ids.add(tokenizer.eos_token_id)

    return tokenizer, model, eos_token_ids


def generate_local(
    model_id: str,
    batch_messages: list[list[dict[str, str]]],
    max_new_tokens: int,
    temperature: float,
    chat_template_kwargs: dict | None = None,
) -> list[str]:
    import torch

    tokenizer, model, eos_token_ids = load_local_model(model_id)

    prompts = chat_prompts(tokenizer, batch_messages, chat_template_kwargs)

    model_inputs = tokenizer(
        prompts,
        add_special_tokens=False,
        return_tensors="pt",
        padding=True,
    ).to(model.device)

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if temperature > 0:
        generation_kwargs.update({"do_sample": True, "temperature": temperature})
    else:
        generation_kwargs["do_sample"] = False

    with torch.inference_mode():
        generated = model.generate(**model_inputs, **generation_kwargs)

    new_tokens = generated[:, model_inputs["input_ids"].shape[1] :]
    outputs = []
    for output_tokens in new_tokens:
        generated_token_count = generated_token_length(
            output_tokens,
            eos_token_ids,
            tokenizer.pad_token_id,
        )
        outputs.append(
            tokenizer.decode(
                output_tokens[:generated_token_count],
                skip_special_tokens=True,
            )
        )
    return outputs


@lru_cache(maxsize=1)
def load_vllm_model(
    model_id: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    tensor_parallel_size: int = 1,
):
    """Start the engine once so a swept process pays the startup cost a single time."""
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.engine.arg_utils import EngineArgs

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    attention_backend = os.environ.get(
        "MPAGUARD_ATTENTION_BACKEND",
        os.environ.get("VLLM_ATTENTION_BACKEND", "TRITON_ATTN"),
    )
    print(f"vLLM attention backend: {attention_backend}", flush=True)
    engine_kwargs = dict(
        model=model_id,
        dtype="auto",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        # A model whose weights do not fit on one card needs its layers split
        # across several; the engine still has to see them all, so this must
        # match the number of visible GPUs.
        tensor_parallel_size=tensor_parallel_size,
        # Off deliberately. Every example shares the system prompt, so caching
        # its KV blocks looks free -- but a request served from a cached prefix
        # computes different logits than one that prefills it, and which
        # requests hit the cache varies. Measured on gemma-3-4b over 100
        # examples, greedy: the same generate() call repeated in one process
        # matched 51/100 with caching on and 100/100 with it off. The runs this
        # script produces get compared against each other, so reproducibility
        # is worth more than the prefill it saves.
        enable_prefix_caching=False,
        seed=0,
    )
    # vLLM 0.27+ rejects VLLM_ATTENTION_BACKEND as unknown; use its EngineArgs
    # field instead. vLLM 0.10 lacks that field, where the environment variable
    # remains the compatible route.
    if "attention_backend" in getattr(EngineArgs, "__annotations__", {}):
        os.environ.pop("VLLM_ATTENTION_BACKEND", None)
        engine_kwargs["attention_backend"] = attention_backend
    else:
        os.environ["VLLM_ATTENTION_BACKEND"] = attention_backend
    engine = LLM(**engine_kwargs)
    return tokenizer, engine


def generate_vllm(
    model_id: str,
    batch_messages: list[list[dict[str, str]]],
    max_new_tokens: int,
    temperature: float,
    chat_template_kwargs: dict | None = None,
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.85,
    tensor_parallel_size: int = 1,
) -> list[str]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    tokenizer, engine = load_vllm_model(
        model_id, max_model_len, gpu_memory_utilization, tensor_parallel_size
    )

    # Tokenize here instead of handing vLLM raw text: apply_chat_template already
    # emits BOS, and vLLM's own tokenization would prepend a second one. This
    # keeps the model input identical to the local: backend.
    prompts = [
        TokensPrompt(
            prompt_token_ids=tokenizer(prompt, add_special_tokens=False).input_ids
        )
        for prompt in chat_prompts(tokenizer, batch_messages, chat_template_kwargs)
    ]

    sampling_params = SamplingParams(
        max_tokens=max_new_tokens,
        # vLLM treats temperature 0 as greedy, matching do_sample=False.
        temperature=max(0.0, temperature),
    )
    outputs = engine.generate(prompts, sampling_params)
    return [output.outputs[0].text for output in outputs]


API_GENERATORS = {
    "openai": generate_openai,
    "anthropic": generate_anthropic,
    "gemini": generate_gemini,
}


def generate(
    backend: str,
    model_id: str,
    batch_messages: list[list[dict[str, str]]],
    max_new_tokens: int,
    temperature: float,
    chat_template_kwargs: dict[str, Any] | None = None,
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.85,
    tensor_parallel_size: int = 1,
) -> list[str]:
    """One batch of message lists in, one raw output string each out."""
    api_generator = API_GENERATORS.get(backend)
    if api_generator is not None:
        # API backends have no batch endpoint here; send them one at a time.
        return [
            api_generator(
                model_id,
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            for messages in batch_messages
        ]
    if backend == "vllm":
        return generate_vllm(
            model_id,
            batch_messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            chat_template_kwargs=chat_template_kwargs,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
        )
    return generate_local(
        model_id,
        batch_messages,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        chat_template_kwargs=chat_template_kwargs,
    )


__all__ = [
    "API_GENERATORS",
    "chat_prompts",
    "generate",
    "generate_anthropic",
    "generate_gemini",
    "generate_local",
    "generate_openai",
    "generate_vllm",
    "load_local_model",
    "load_vllm_model",
    "messages_to_prompt",
    "split_model_spec",
]
