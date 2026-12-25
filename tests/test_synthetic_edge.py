from __future__ import annotations

from collections import Counter

from pypinyin import Style, pinyin

from data_pipeline.synthetic_edge import (
    ASR_RULES,
    add_synthetic_asr_noise,
    derive_asr_record,
    generate_synthetic_records,
)
from eval.nlu_contract import normalize_output


def test_synthetic_record_counts_and_contract() -> None:
    rows = generate_synthetic_records()
    assert len(rows) == 1_081
    assert Counter(row["split"] for row in rows) == {
        "train": 899,
        "dev": 88,
        "test": 94,
    }
    assert len({row["sample_id"] for row in rows}) == len(rows)
    assert len({row["query"] for row in rows}) == len(rows)
    for row in rows:
        normalize_output(row["gold"])

    test_rows = [row for row in rows if row["split"] == "test"]
    boundary = Counter(row["gold"]["intent"] for row in test_rows if row["subset"] == "boundary")
    assert boundary == {"reject": 35, "clarify": 35}
    dev_boundary = Counter(
        row["gold"]["intent"]
        for row in rows
        if row["split"] == "dev" and row["subset"] == "boundary"
    )
    assert dev_boundary == {"reject": 20, "clarify": 20}


def test_asr_substitution_tables_use_available_homophone_readings() -> None:
    for version, rules in ASR_RULES.items():
        for source, target in rules["replacements"].items():
            source_readings = set(pinyin(source, style=Style.NORMAL, heteronym=True)[0])
            target_readings = set(pinyin(target, style=Style.NORMAL, heteronym=True)[0])
            assert source_readings & target_readings, (version, source, target)


def test_noise_is_deterministic_and_version_specific() -> None:
    text = "请帮我把卧室空调调到二十五度，然后播放稻香。"
    train_first = add_synthetic_asr_noise(text, rule_version="train_v1", salt="case-1")
    train_second = add_synthetic_asr_noise(text, rule_version="train_v1", salt="case-1")
    dev = add_synthetic_asr_noise(text, rule_version="dev_v1", salt="case-1")
    test = add_synthetic_asr_noise(text, rule_version="test_v1", salt="case-1")

    assert train_first == train_second
    assert len({train_first, dev, test}) == 3
    assert all(
        not any(mark in value for mark in "，。！？、") for value in (train_first, dev, test)
    )
    assert all(value != text for value in (train_first, dev, test))


def test_derived_asr_preserves_parent_group_and_gold() -> None:
    parent = next(
        row
        for row in generate_synthetic_records()
        if row["split"] == "train" and row["task_type"] == "standard"
    )
    derived = derive_asr_record(parent, sample_id="derived-1", rule_version="train_v1")

    assert derived["group_id"] == parent["group_id"]
    assert derived["gold"] == parent["gold"]
    assert derived["noise_parent"] == parent["sample_id"]
    assert derived["query"] != parent["query"]
