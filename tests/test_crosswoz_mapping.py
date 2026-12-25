from __future__ import annotations

import csv
import json
from pathlib import Path

from data_pipeline.crosswoz_mapping import (
    OOD_HELD_OUT_INTENTS,
    SLOT_TO_CANONICAL,
    map_dialog_acts,
    mapping_rows,
)

ROOT = Path(__file__).parents[1]
CSV_PATH = ROOT / "data_pipeline" / "label_mapping.csv"


def test_csv_is_the_complete_public_mapping_table() -> None:
    with CSV_PATH.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert reader.fieldnames == [
            "source",
            "raw_act_type",
            "raw_domain",
            "raw_slot",
            "canonical_intent",
            "canonical_slot",
            "convert_rule",
            "required_note",
            "included",
        ]

    expected = mapping_rows()
    assert len(rows) == len(expected) == 55
    actual_by_key = {(row["raw_act_type"], row["raw_domain"], row["raw_slot"]): row for row in rows}
    expected_by_key = {
        (row["raw_act_type"], row["raw_domain"], row["raw_slot"]): row for row in expected
    }
    assert len(actual_by_key) == len(rows)
    assert actual_by_key == expected_by_key
    assert sum(row["included"] == "true" for row in rows) == 49
    assert sum(row["included"] == "false" for row in rows) == 6
    assert len(SLOT_TO_CANONICAL) == 21

    select_rows = [row for row in rows if row["raw_act_type"] == "Select"]
    assert len(select_rows) == 3
    assert {row["canonical_intent"] for row in select_rows} == {
        "select_attraction",
        "select_hotel",
        "select_restaurant",
    }
    assert all(row["included"] == "false" for row in select_rows)


def test_inform_and_request_merge_by_act_type_and_domain() -> None:
    result = map_dialog_acts(
        [
            ["Inform", "酒店", "名称", "苏州大酒店"],
            ["Inform", "酒店", "评分", "4.5分以上"],
            ["Inform", "酒店", "酒店设施-无烟房", "是"],
            ["Request", "酒店", "电话", ""],
            ["Request", "酒店", "酒店设施-吹风机", ""],
        ]
    )

    assert result.gold == [
        {
            "intent": "inform_hotel",
            "slots": {
                "name": "苏州大酒店",
                "rating": "4.5分以上",
                "hotel_facility": "无烟房",
            },
        },
        {
            "intent": "request_hotel",
            "slots": {
                "requested_phone": "true",
                "requested_hotel_facility": "吹风机",
            },
        },
    ]
    assert result.stats.mapped_task_acts == 5
    assert result.stats.emitted_actions == 2
    assert result.stats.conflict_splits == 0
    assert result.stats.anomaly_count == 0


def test_conflicting_facilities_split_and_copy_common_slots() -> None:
    result = map_dialog_acts(
        [
            ["Inform", "酒店", "价格", "300-500元"],
            ["Inform", "酒店", "酒店设施-无烟房", "是"],
            ["Inform", "酒店", "酒店设施-吹风机", "是"],
            ["Inform", "酒店", "酒店设施-无烟房", "是"],
        ]
    )

    assert result.gold == [
        {
            "intent": "inform_hotel",
            "slots": {"price_range": "300-500元", "hotel_facility": "无烟房"},
        },
        {
            "intent": "inform_hotel",
            "slots": {"price_range": "300-500元", "hotel_facility": "吹风机"},
        },
    ]
    assert result.stats.conflict_splits == 1
    assert result.stats.emitted_actions == 2


def test_repeated_plain_slot_with_distinct_values_is_lossless() -> None:
    result = map_dialog_acts(
        [
            ["Inform", "餐馆", "评分", "5分"],
            ["Inform", "餐馆", "推荐菜", "宫保鸡丁"],
            ["Inform", "餐馆", "推荐菜", "鱼香肉丝"],
        ]
    )

    assert result.gold == [
        {
            "intent": "inform_restaurant",
            "slots": {"rating": "5分", "recommended_dishes": "宫保鸡丁"},
        },
        {
            "intent": "inform_restaurant",
            "slots": {"rating": "5分", "recommended_dishes": "鱼香肉丝"},
        },
    ]
    assert result.stats.conflict_splits == 1


def test_three_conflicting_values_produce_unique_actions() -> None:
    result = map_dialog_acts(
        [
            ["Inform", "餐馆", "评分", "5分"],
            ["Inform", "餐馆", "推荐菜", "宫保鸡丁"],
            ["Inform", "餐馆", "推荐菜", "鱼香肉丝"],
            ["Inform", "餐馆", "推荐菜", "麻婆豆腐"],
        ]
    )

    assert result.gold == [
        {
            "intent": "inform_restaurant",
            "slots": {"rating": "5分", "recommended_dishes": "宫保鸡丁"},
        },
        {
            "intent": "inform_restaurant",
            "slots": {"rating": "5分", "recommended_dishes": "鱼香肉丝"},
        },
        {
            "intent": "inform_restaurant",
            "slots": {"rating": "5分", "recommended_dishes": "麻婆豆腐"},
        },
    ]
    assert result.stats.conflict_splits == 2
    assert len(result.gold) == len(
        {json.dumps(action, ensure_ascii=False, sort_keys=True) for action in result.gold}
    )


def test_request_ordinary_slots_are_true_but_facility_keeps_suffix() -> None:
    result = map_dialog_acts(
        [
            ["Request", "酒店", "名称", ""],
            ["Request", "酒店", "酒店设施-SPA", "ignored"],
        ]
    )

    assert result.gold == {
        "intent": "request_hotel",
        "slots": {
            "requested_name": "true",
            "requested_hotel_facility": "SPA",
        },
    }


def test_select_and_general_are_retained_outside_gold() -> None:
    result = map_dialog_acts(
        [
            ["Select", "景点", "源领域", "餐馆"],
            ["General", "thank", "none", "none"],
            ["General", "greet", "none", "none"],
        ]
    )

    assert result.gold is None
    assert len(result.select_observations) == 1
    select = result.select_observations[0]
    assert select.canonical_intent == "select_attraction"
    assert select.canonical_slot == "source_domain"
    assert select.canonical_value == "restaurant"
    assert [(item.domain, item.slot, item.value) for item in result.commentary] == [
        ("thank", "none", "none"),
        ("greet", "none", "none"),
    ]
    assert result.stats.total_acts == 3
    assert result.stats.mapped_task_acts == 0
    assert result.stats.excluded_select == 1
    assert result.stats.excluded_general == 2
    assert result.stats.emitted_actions == 0
    assert result.stats.anomaly_count == 0


def test_select_is_metadata_when_a_task_action_also_exists() -> None:
    result = map_dialog_acts(
        [
            ["Select", "酒店", "源领域", "景点"],
            ["Inform", "酒店", "名称", "湖景酒店"],
        ]
    )

    assert result.gold == {"intent": "inform_hotel", "slots": {"name": "湖景酒店"}}
    assert len(result.select_observations) == 1
    assert result.select_observations[0].canonical_intent == "select_hotel"
    assert result.stats.excluded_select == 1
    assert result.stats.mapped_task_acts == 1


def test_malformed_and_unmapped_items_are_counted_and_skipped() -> None:
    result = map_dialog_acts(
        [
            "not-a-list",
            ["Inform", "酒店", "名称"],
            ["Inform", "酒店", "名称", 123],
            ["", "酒店", "名称", "value"],
            ["Inform", "酒店", "酒店设施-", "是"],
            ["Cancel", "酒店", "名称", "value"],
            ["Inform", "未知", "名称", "value"],
            ["Inform", "餐馆", "地址", "value"],
            ["Select", "景点", "源领域", "未知领域"],
            ["Inform", "酒店", "名称", ""],
        ]
    )

    assert result.gold is None
    assert result.stats.total_acts == 10
    assert result.stats.malformed == 5
    assert result.stats.unmapped_act_type == 1
    assert result.stats.unmapped_domain == 1
    assert result.stats.unmapped_slot == 1
    assert result.stats.invalid_value == 2
    assert result.stats.anomaly_count == 10


def test_non_list_container_is_one_malformed_item() -> None:
    for invalid in (None, {}, ("Inform", "酒店", "名称", "value")):
        result = map_dialog_acts(invalid)
        assert result.gold is None
        assert result.stats.total_acts == 1
        assert result.stats.malformed == 1
        assert result.stats.anomaly_count == 1


def test_reserved_travel_intents_remain_mappable_for_ood_evaluation() -> None:
    result = map_dialog_acts(
        [
            ["Inform", "出租", "出发地", "机场"],
            ["Inform", "地铁", "目的地", "火车站"],
            ["Request", "出租", "车牌", ""],
            ["Request", "地铁", "出发地附近地铁站", ""],
        ]
    )

    assert {action["intent"] for action in result.gold} == set(OOD_HELD_OUT_INTENTS)
    assert set(OOD_HELD_OUT_INTENTS) == {
        "inform_taxi",
        "inform_metro",
        "request_taxi",
        "request_metro",
    }
    assert result.stats.mapped_task_acts == 4
    assert result.stats.emitted_actions == 4
    assert result.stats.anomaly_count == 0
