from __future__ import annotations

from pathlib import Path

import pytest

from training.prompting import (
    FEW_SHOT_TRAIN_IDS,
    build_prompt_messages,
    compile_schema,
    load_few_shot_examples,
)

ROOT = Path(__file__).parents[1]
TRAIN_PATH = ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "train.jsonl"


def test_schema_variants_keep_ood_sets_isolated() -> None:
    base = {item.name: item for item in compile_schema("base")}
    dev_ood = {item.name: item for item in compile_schema("dev_ood")}
    locked_ood = {item.name: item for item in compile_schema("locked_test_ood")}

    assert set(base["set_ac"].required_slots) == {"room", "temperature"}
    assert "inform_hotel" in base
    assert "hotel_facility" in base["inform_hotel"].allowed_slots
    assert "book_flight" not in base
    assert "inform_metro" not in base

    assert "book_flight" in dev_ood
    assert "inform_metro" not in dev_ood
    assert set(dev_ood["translate_text"].required_slots) == {
        "target_language",
        "text",
    }

    assert "inform_metro" in locked_ood
    assert "requested_destination_station" in locked_ood["request_metro"].allowed_slots
    assert "book_flight" not in locked_ood


@pytest.mark.skipif(not TRAIN_PATH.is_file(), reason="local v1 dataset is Git-ignored")
def test_fixed_few_shot_examples_are_train_only() -> None:
    examples = load_few_shot_examples(TRAIN_PATH)
    assert tuple(row["sample_id"] for row in examples) == FEW_SHOT_TRAIN_IDS
    assert all(row["split"] == "train" for row in examples)
    assert all(not row["history"] for row in examples)


@pytest.mark.skipif(not TRAIN_PATH.is_file(), reason="local v1 dataset is Git-ignored")
def test_base_uses_few_shot_but_ood_is_zero_shot() -> None:
    examples = load_few_shot_examples(TRAIN_PATH)
    base_row = {
        "schema_id": "base",
        "query": "把书房空调调到二十度",
        "history": [],
    }
    ood_row = {
        "schema_id": "dev_ood",
        "query": "帮我订明天去上海的机票",
        "history": [],
    }

    base_messages = build_prompt_messages(base_row, examples)
    ood_messages = build_prompt_messages(ood_row, examples)

    assert len(base_messages) == 1 + 2 * len(FEW_SHOT_TRAIN_IDS) + 1
    assert sum(message["role"] == "assistant" for message in base_messages) == len(
        FEW_SHOT_TRAIN_IDS
    )
    assert len(ood_messages) == 2
    assert ood_messages[0]["role"] == "system"
    assert "book_flight" in ood_messages[0]["content"]
    assert "inform_metro" not in ood_messages[0]["content"]


@pytest.mark.skipif(not TRAIN_PATH.is_file(), reason="local v1 dataset is Git-ignored")
def test_history_is_rendered_before_current_request() -> None:
    examples = load_few_shot_examples(TRAIN_PATH)
    row = {
        "schema_id": "base",
        "query": "改到晚上十点",
        "history": [
            {"role": "user", "content": "明早八点提醒我交报告"},
            {"role": "assistant", "content": "好的"},
        ],
    }
    messages = build_prompt_messages(row, examples)
    current = messages[-1]["content"]

    assert current.index("对话历史") < current.index("明早八点") < current.index("当前请求")
    assert current.rstrip().endswith("改到晚上十点")
