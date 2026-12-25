from __future__ import annotations

import pytest

from training.minirbt_data import locate_slot_spans


def test_locate_slot_spans_uses_normalized_character_mapping() -> None:
    query = "把  主卧 空调调到 22.5 度"

    spans, error = locate_slot_spans(
        query,
        {"room": "主卧", "temperature": "22.5度"},
    )

    assert error is None
    room_start, room_end = spans["room"]
    temp_start, temp_end = spans["temperature"]
    assert query[room_start:room_end] == "主卧"
    assert query[temp_start:temp_end].replace(" ", "") == "22.5度"


def test_locate_slot_spans_rejects_missing_and_ambiguous_values() -> None:
    spans, error = locate_slot_spans("播放七里香", {"song": "稻香"})
    assert spans == {}
    assert error == "span_not_found:song"

    spans, error = locate_slot_spans("北京到北京", {"city": "北京", "destination": "北京"})
    assert spans == {}
    assert error == "ambiguous_identical_slot_values"


def test_decode_bio_requires_well_formed_spans() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from training.minirbt_model import decode_bio

    query = "北京明天天气"
    offsets = [(0, 0), (0, 2), (2, 4), (4, 6), (0, 0)]
    slot_ids = [0, 35, 37, 0, 0]
    assert decode_bio(query, offsets, slot_ids) == {"city": "北京", "date": "明天"}

    assert decode_bio(query, offsets, [0, 36, 0, 0, 0]) is None
