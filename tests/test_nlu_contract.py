from __future__ import annotations

from decimal import Decimal

import pytest

from eval.nlu_contract import (
    RESERVED_ERROR_CODES,
    SchemaValidationError,
    StrictJSONError,
    normalize_output,
    normalize_slot_value,
    strict_json_loads,
)


@pytest.mark.parametrize(
    "raw",
    [
        '```json\n{"intent":"reject","slots":{}}\n```',
        '{"intent":"reject","slots":{}} trailing',
        '{"value":NaN}',
        '{"value":Infinity}',
        '{"value":-Infinity}',
        '{"key":1,"key":2}',
        '{"nested":{"key":1,"key":2}}',
        "",
    ],
)
def test_strict_json_rejects_non_json_and_ambiguous_submissions(raw: str) -> None:
    with pytest.raises(StrictJSONError):
        strict_json_loads(raw)


def test_strict_json_uses_exact_decimal_and_accepts_surrounding_whitespace() -> None:
    parsed = strict_json_loads('  {"value": 1.500}  ')
    assert parsed == {"value": Decimal("1.500")}


def test_normalization_compresses_text_and_slots() -> None:
    normalized = normalize_output(
        {
            " Intent ": " SET_AC ",
            "SLOTS": {
                " Room ": "  LIVING   ROOM  ",
                "Ｔｅｍｐｅｒａｔｕｒｅ": " 二十四 ",
            },
        }
    )
    assert normalized.kind == "action"
    assert normalized.to_jsonable() == {
        "intent": "set_ac",
        "slots": {"room": "living room", "temperature": "24"},
    }


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("二十四", "24"),
        ("两", "2"),
        ("一百零五", "105"),
        ("一千零二十", "1020"),
        ("一亿零三百万", "103000000"),
        ("三点五", "3.5"),
        ("二十四度", "24度"),
        ("两度", "2度"),
        ("五分钟", "5分钟"),
        ("两小时", "2小时"),
        ("三天", "3天"),
        ("十元", "10元"),
        ("一百公里", "100公里"),
        ("五米", "5米"),
        ("两个", "2个"),
        ("二手", "二手"),
        ("五一广场", "五一广场"),
        ("二号线", "二号线"),
        ("二十四节气", "二十四节气"),
        ("一百二", "一百二"),
    ],
)
def test_chinese_number_normalization_is_conservative(raw: str, expected: str) -> None:
    assert normalize_slot_value(raw) == expected


def test_numeric_slot_values_are_canonical_strings() -> None:
    assert normalize_slot_value(Decimal("24.00")) == "24"
    assert normalize_slot_value(Decimal("1.2500")) == "1.25"
    assert normalize_slot_value(3) == "3"
    assert normalize_slot_value(2.5) == "2.5"


def test_single_object_and_single_element_array_are_not_equivalent() -> None:
    action = {"intent": "turn_on_light", "slots": {"room": "bedroom"}}
    single = normalize_output(action)
    wrapped = normalize_output([action])
    assert single.kind == "action"
    assert wrapped.kind == "multi"
    assert single != wrapped


def test_multi_actions_are_order_independent_but_duplicates_are_rejected() -> None:
    first = {"intent": "set_light", "slots": {"room": "客厅"}}
    second = {"intent": "set_ac", "slots": {"temperature": "24度"}}
    left = normalize_output([first, second])
    right = normalize_output([second, first])
    assert left == right

    with pytest.raises(SchemaValidationError, match="duplicate actions"):
        normalize_output([first, first])
    with pytest.raises(SchemaValidationError, match="duplicate actions"):
        normalize_output(
            [
                first,
                {
                    "Intent": " SET_LIGHT ",
                    "Slots": {" Room ": " 客厅 "},
                },
            ]
        )


def test_clarify_missing_slots_are_unordered_and_unique() -> None:
    first = normalize_output({"intent": "clarify", "missing_slots": ["Time", " Room "]})
    second = normalize_output({"intent": "clarify", "missing_slots": ["room", "time"]})
    assert first == second
    with pytest.raises(SchemaValidationError, match="duplicate missing"):
        normalize_output({"intent": "clarify", "missing_slots": ["Time", " time "]})


@pytest.mark.parametrize(
    "value",
    [
        [],
        {"intent": "reject", "slots": {"room": "客厅"}},
        {"intent": "reject"},
        {"intent": "clarify", "missing_slots": []},
        {"intent": "clarify", "missing_slots": ["room", "room"]},
        {"intent": "clarify", "slots": {}},
        {"intent": "set_ac", "slots": []},
        {"intent": "set_ac", "slots": {"temperature": True}},
        {"intent": "set_ac", "slots": {"temperature": None}},
        [{"intent": "reject", "slots": {}}],
        [{"intent": "clarify", "missing_slots": ["room"]}],
        {"intent": "set_ac", "slots": {}, "extra": 1},
        {"intent": "set_ac", "Intent": "set_light", "slots": {}},
    ],
)
def test_invalid_schema_forms_are_rejected(value: object) -> None:
    with pytest.raises(SchemaValidationError):
        normalize_output(value)


def test_normalized_slot_and_action_keys_must_not_collide() -> None:
    with pytest.raises(SchemaValidationError, match="duplicate normalized slot key"):
        normalize_output(
            {
                "intent": "set_ac",
                "slots": {"Room": "客厅", " room ": "卧室"},
            }
        )


def test_asr_noise_error_is_reserved_but_not_a_structural_error() -> None:
    assert RESERVED_ERROR_CODES == ("asr_noise_error",)
