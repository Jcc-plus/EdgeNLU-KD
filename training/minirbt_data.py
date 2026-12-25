"""Supported-subset construction for the MiniRBT intent+BIO baseline."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

SUPPORTED_INTENTS = (
    "inform_attraction",
    "inform_hotel",
    "inform_restaurant",
    "set_alarm",
    "set_timer",
    "set_ac",
    "navigate",
    "play_music",
    "send_message",
    "get_weather",
    "open_app",
)
INTENT_TO_ID = {intent: index for index, intent in enumerate(SUPPORTED_INTENTS)}
ID_TO_INTENT = {index: intent for intent, index in INTENT_TO_ID.items()}

SLOT_TYPES = (
    "name",
    "visit_duration",
    "rating",
    "ticket_price",
    "price_range",
    "hotel_type",
    "hotel_facility",
    "recommended_dishes",
    "average_cost",
    "time",
    "duration",
    "room",
    "temperature",
    "destination",
    "song",
    "contact",
    "content",
    "city",
    "date",
    "app",
)
SLOT_BIO_LABELS = ["O"]
for _slot_type in SLOT_TYPES:
    SLOT_BIO_LABELS.extend([f"B-{_slot_type}", f"I-{_slot_type}"])
SLOT_LABEL_TO_ID = {label: index for index, label in enumerate(SLOT_BIO_LABELS)}
SLOT_ID_TO_LABEL = {index: label for label, index in SLOT_LABEL_TO_ID.items()}

_WHITESPACE_RE = re.compile(r"\s+")


class MiniRBTDataError(ValueError):
    """Raised when a supported-subset example cannot be aligned safely."""


def _normalize_with_mapping(text: str) -> tuple[str, list[int], list[int]]:
    characters: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for original_index, original_character in enumerate(text):
        normalized = unicodedata.normalize("NFKC", original_character).lower()
        for normalized_character in normalized:
            if normalized_character.isspace():
                continue
            characters.append(normalized_character)
            starts.append(original_index)
            ends.append(original_index + 1)
    return "".join(characters), starts, ends


def _normalize_value(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).lower()
    return _WHITESPACE_RE.sub("", normalized)


def locate_slot_spans(
    query: str,
    slots: dict[str, str],
) -> tuple[dict[str, tuple[int, int]], str | None]:
    """Locate every gold slot value in the raw query without fuzzy guessing."""

    normalized_query, starts, ends = _normalize_with_mapping(query)
    normalized_values: dict[str, str] = {}
    for slot, value in slots.items():
        if not isinstance(slot, str) or not isinstance(value, str) or not value.strip():
            return {}, "empty_or_non_string_slot"
        normalized_value = _normalize_value(value)
        if not normalized_value:
            return {}, "empty_normalized_value"
        normalized_values[slot] = normalized_value
    if len(set(normalized_values.values())) != len(normalized_values):
        return {}, "ambiguous_identical_slot_values"

    spans: dict[str, tuple[int, int]] = {}
    for slot, normalized_value in sorted(
        normalized_values.items(),
        key=lambda item: (-len(item[1]), item[0]),
    ):
        search_from = 0
        found: tuple[int, int] | None = None
        while True:
            position = normalized_query.find(normalized_value, search_from)
            if position < 0:
                break
            start = starts[position]
            end = ends[position + len(normalized_value) - 1]
            if all(
                end <= other_start or start >= other_end
                for other_start, other_end in spans.values()
            ):
                found = (start, end)
                break
            search_from = position + 1
        if found is None:
            return {}, f"span_not_found:{slot}"
        spans[slot] = found
    return spans, None


def _slot_labels_for_tokens(
    offsets: list[tuple[int, int]],
    spans: dict[str, tuple[int, int]],
) -> list[int] | None:
    labels = [SLOT_LABEL_TO_ID["O"]] * len(offsets)
    span_items = list(spans.items())
    for slot, (span_start, span_end) in span_items:
        token_indexes: list[int] = []
        for index, (token_start, token_end) in enumerate(offsets):
            if token_start == token_end:
                continue
            overlap = min(token_end, span_end) - max(token_start, span_start)
            if overlap > 0:
                overlapping = [
                    other_slot
                    for other_slot, (other_start, other_end) in span_items
                    if min(token_end, other_end) - max(token_start, other_start) > 0
                ]
                if set(overlapping) != {slot}:
                    return None
                token_indexes.append(index)
        if not token_indexes:
            return None
        labels[token_indexes[0]] = SLOT_LABEL_TO_ID[f"B-{slot}"]
        for token_index in token_indexes[1:]:
            labels[token_index] = SLOT_LABEL_TO_ID[f"I-{slot}"]
    return labels


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise MiniRBTDataError(f"{path}:{line_number}: blank line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise MiniRBTDataError(f"{path}:{line_number}: expected object")
            rows.append(row)
    return rows


def extract_supported_examples(
    rows: Iterable[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int = 192,
    expected_split: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    source_count = 0
    subset_counts: Counter[str] = Counter()
    intent_counts: Counter[str] = Counter()
    skip_reasons: Counter[str] = Counter()

    for row in rows:
        if row.get("split") != expected_split:
            raise MiniRBTDataError(f"expected split {expected_split!r}, got {row.get('split')!r}")
        source_count += 1
        gold = row.get("gold")
        sample_id = str(row.get("sample_id"))
        if not isinstance(gold, dict) or gold.get("intent") not in INTENT_TO_ID:
            skipped.append({"sample_id": sample_id, "reason": "unsupported_intent_or_multi"})
            skip_reasons["unsupported_intent_or_multi"] += 1
            continue
        query = row.get("query")
        slots = gold.get("slots")
        if not isinstance(query, str) or not isinstance(slots, dict) or not slots:
            skipped.append({"sample_id": sample_id, "reason": "missing_query_or_slots"})
            skip_reasons["missing_query_or_slots"] += 1
            continue
        unknown_slots = set(slots) - set(SLOT_TYPES)
        if unknown_slots:
            skipped.append(
                {"sample_id": sample_id, "reason": f"unsupported_slots:{sorted(unknown_slots)}"}
            )
            skip_reasons["unsupported_slot"] += 1
            continue
        spans, span_error = locate_slot_spans(query, slots)
        if span_error:
            skipped.append({"sample_id": sample_id, "reason": span_error})
            skip_reasons[span_error.split(":", 1)[0]] += 1
            continue

        encoded = tokenizer(
            query,
            return_tensors=None,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )
        offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
        slot_labels = _slot_labels_for_tokens(offsets, spans)
        if slot_labels is None:
            skipped.append({"sample_id": sample_id, "reason": "token_span_conflict"})
            skip_reasons["token_span_conflict"] += 1
            continue
        covered_ends = [end for start, end in offsets if end > start]
        if not covered_ends or max(covered_ends) < len(query):
            # This guard is practically unreachable for the 97-character v1 queries,
            # but prevents silently truncated gold spans on future datasets.
            skipped.append({"sample_id": sample_id, "reason": "truncated_span"})
            skip_reasons["truncated_span"] += 1
            continue

        intent = str(gold["intent"])
        records.append(
            {
                "sample_id": sample_id,
                "query": query,
                "subset": row["subset"],
                "group_id": row["group_id"],
                "gold": gold,
                "input_ids": list(encoded["input_ids"]),
                "attention_mask": list(encoded["attention_mask"]),
                "token_type_ids": list(
                    encoded.get("token_type_ids", [0] * len(encoded["input_ids"]))
                ),
                "intent_label": INTENT_TO_ID[intent],
                "slot_labels": slot_labels,
            }
        )
        subset_counts[str(row["subset"])] += 1
        intent_counts[intent] += 1

    summary = {
        "expected_split": expected_split,
        "source_rows": source_count,
        "supported_rows": len(records),
        "coverage": round(len(records) / source_count, 6) if source_count else 0.0,
        "by_subset": dict(sorted(subset_counts.items())),
        "by_intent": dict(sorted(intent_counts.items())),
        "skip_reasons": dict(skip_reasons.most_common()),
    }
    return records, summary, skipped
