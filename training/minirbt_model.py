"""MiniRBT-H256 model and strict BIO decoding for the discriminative baseline."""

from __future__ import annotations

import json
from typing import Any

import torch
from torch import nn
from transformers import BertModel

from eval.nlu_contract import SchemaValidationError, normalize_output
from training.minirbt_data import (
    ID_TO_INTENT,
    INTENT_TO_ID,
    SLOT_ID_TO_LABEL,
    SLOT_LABEL_TO_ID,
    SLOT_TYPES,
)


class MiniRBTNLU(nn.Module):
    def __init__(self, pretrained_path: str, *, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = BertModel.from_pretrained(
            pretrained_path,
            local_files_only=True,
            add_pooling_layer=False,
        )
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden_size, len(INTENT_TO_ID))
        self.slot_head = nn.Linear(hidden_size, len(SLOT_LABEL_TO_ID))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        hidden = self.dropout(output.last_hidden_state)
        intent_logits = self.intent_head(hidden[:, 0, :])
        slot_logits = self.slot_head(hidden)
        return intent_logits, slot_logits


def decode_bio(
    query: str,
    offsets: list[tuple[int, int]],
    slot_ids: list[int],
) -> dict[str, str] | None:
    """Decode an exact character BIO span sequence into unified slots."""

    slots: dict[str, str] = {}
    active_slot: str | None = None
    active_start: int | None = None
    active_end: int | None = None

    def flush() -> bool:
        nonlocal active_slot, active_start, active_end
        if active_slot is None:
            return True
        if active_start is None or active_end is None or active_slot in slots:
            return False
        slots[active_slot] = query[active_start:active_end].strip()
        active_slot = None
        active_start = None
        active_end = None
        return True

    for (token_start, token_end), label_id in zip(offsets, slot_ids, strict=True):
        label = SLOT_ID_TO_LABEL[int(label_id)]
        if token_start == token_end:
            continue
        if label == "O":
            if not flush():
                return None
            continue
        prefix, slot_type = label.split("-", 1)
        if slot_type not in SLOT_TYPES:
            return None
        if prefix == "B":
            if not flush():
                return None
            active_slot = slot_type
            active_start = token_start
            active_end = token_end
        elif prefix == "I":
            if active_slot != slot_type or active_start is None:
                return None
            active_end = token_end
        else:
            return None
    if not flush():
        return None
    return slots


def predict_raw(
    model: MiniRBTNLU,
    tokenizer: Any,
    query: str,
    *,
    device: torch.device,
    max_length: int = 192,
) -> tuple[str, dict[str, Any] | None, list[int], list[int]]:
    encoded = tokenizer(
        query,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    offsets = [(int(start), int(end)) for start, end in encoded.pop("offset_mapping")[0].tolist()]
    model_inputs = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        intent_logits, slot_logits = model(**model_inputs)
    intent_id = int(intent_logits.argmax(dim=-1).item())
    slot_ids = [int(value) for value in slot_logits[0].argmax(dim=-1).tolist()]
    slots = decode_bio(query, offsets, slot_ids)
    raw_output: dict[str, Any] | None
    if slots is None:
        raw_output = None
    else:
        raw_output = {"intent": ID_TO_INTENT[intent_id], "slots": slots}
    return ID_TO_INTENT[intent_id], raw_output, intent_id, slot_ids


def valid_normalized_prediction(raw_output: dict[str, Any] | None) -> bool:
    if raw_output is None:
        return False
    try:
        normalize_output(raw_output)
    except SchemaValidationError:
        return False
    return True


def canonical_json(raw_output: dict[str, Any] | None) -> str:
    if raw_output is None:
        return ""
    return json.dumps(raw_output, ensure_ascii=False, separators=(",", ":"))
