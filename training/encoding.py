"""Shared zero-shot SFT tokenization and encoding helpers for Step 2–3."""

from __future__ import annotations

import json
from typing import Any

from training.prompting import PROMPT_VERSION, build_prompt_messages

TEACHER_PROMPT_VERSION = "teacher_sft_zero_shot_v1"


class EncodingError(RuntimeError):
    """Raised when chat-template rendering, prefix alignment, or length fails."""


def extract_token_ids(encoded: Any) -> list[int]:
    """Normalize tokenizer/apply_chat_template outputs into a flat int list."""

    if hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    elif isinstance(encoded, dict):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise EncodingError(f"expected single sequence token IDs, got batch={len(encoded)}")
        encoded = encoded[0]
    return [int(token_id) for token_id in encoded]


def canonical_gold_json(gold: Any) -> str:
    """Serialize a gold label deterministically as compact UTF-8 JSON."""

    return json.dumps(
        gold,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def encode_sft_example(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    max_length: int,
) -> tuple[list[int], list[int], int]:
    """Encode one row using the shared zero-shot prompt (`teacher_sft_zero_shot_v1`).

    Drops oldest history turns if needed to fit within ``max_length``. Guarantees
    that ``prompt_ids`` is an exact token prefix of ``full_ids`` and masks all
    prompt tokens with ``-100`` in ``labels``.
    """

    assistant = canonical_gold_json(row["gold"])
    original_history = list(row.get("history") or [])
    last_full_length = 0
    for history_length in range(len(original_history), -1, -1):
        candidate = dict(row)
        candidate["history"] = original_history[-history_length:] if history_length else []
        messages = build_prompt_messages(candidate, ())
        prompt_ids = extract_token_ids(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        full_messages = [*messages, {"role": "assistant", "content": assistant}]
        full_ids = extract_token_ids(
            tokenizer.apply_chat_template(
                full_messages,
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        )
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise EncodingError(
                f"prompt is not a token prefix of the full conversation: {row.get('sample_id')}"
            )
        last_full_length = len(full_ids)
        if len(full_ids) <= max_length:
            labels = list(full_ids)
            labels[: len(prompt_ids)] = [-100] * len(prompt_ids)
            return list(full_ids), labels, len(prompt_ids)
    raise EncodingError(
        f"sample exceeds max_length even without history: {row.get('sample_id')} "
        f"length={last_full_length} max_length={max_length}"
    )


def render_zero_shot_prompt(tokenizer: Any, row: dict[str, Any]) -> str:
    """Render the zero-shot inference prompt matching ``encode_sft_example``."""

    messages = build_prompt_messages(row, ())
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


__all__ = [
    "PROMPT_VERSION",
    "TEACHER_PROMPT_VERSION",
    "EncodingError",
    "canonical_gold_json",
    "encode_sft_example",
    "extract_token_ids",
    "render_zero_shot_prompt",
]
